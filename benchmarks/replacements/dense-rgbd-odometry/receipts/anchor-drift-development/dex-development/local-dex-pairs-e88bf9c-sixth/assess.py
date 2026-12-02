"""Assess the frozen SDK on the opened sixth development cohort, using original annotations."""

import gzip
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

root = Path(__file__).resolve().parent
data = root.parent / "dex-planar-grasp-transfer"
repo = Path("/home/hugh/tc/evidencescene-v3.1")
bench = repo / "benchmarks/replacements/dense-rgbd-odometry"
sys.path.insert(0, str(bench))
from audit_development_poses import independent_score
from compare_dex_development_accuracy import compare, track
from frozen_pose_workers import verify_raw
from publication_pair import checksum
from score_dex_pair import MODELS, polar_so3
from summarize_open_dex_cohorts import combine

receipts = bench / "receipts/anchor-drift-development"
dex = receipts / "dex-development"
native = dex / "matched-t4-planar-grasp-transfer"
dest = dex / "local-dex-pairs-e88bf9c-sixth"
old_lock = json.loads((receipts / "planar-grasp-t4-workers.json").read_bytes())
lock = json.loads((root / "workers.json").read_bytes())
plan = json.loads((data / "plan.json").read_bytes())
frozen_rows = json.loads((native / "rows.json").read_bytes())
by_key = {
    (r["subject"], r["session"], r["camera"], r["target"]): r for r in frozen_rows
}
if len(by_key) != len(frozen_rows) or len(by_key) != 32:
    raise ValueError("wrong development roster")
rows = []
devices = {}
boot = None


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def check_score(a, b):
    for key in ("denominator", "published", "over90"):
        if a[key] != b[key]:
            raise ValueError("independent coverage or rotation audit failed")
    if abs(a["auc"] - b["auc"]) > 1e-10:
        raise ValueError(f"independent ADD audit failed: {a} vs {b}")


with TemporaryDirectory(dir=dex) as tmp:
    out = Path(tmp) / "receipt"
    out.mkdir()
    with (
        tarfile.open(native / "paired-tracks.tar.gz") as remote,
        tarfile.open(out / "candidate-tracks.tar.gz", "w:gz") as local,
    ):
        for clip in plan:
            sub, scene, cam = (clip[k] for k in ("subject", "session", "camera"))
            if sub.split("-")[-1] not in {"01", "02"}:
                raise ValueError("expected opened subjects")
            shard = data / "data" / sub / (scene + ".tar")
            shard_sha = checksum(shard)
            with tarfile.open(shard) as source:
                meta = yaml.safe_load(source.extractfile("meta.yml"))
                truth = []
                for i in range(clip["frames"]):
                    with np.load(
                        io.BytesIO(
                            source.extractfile(f"{cam}/labels_{i:06d}.npz").read()
                        ),
                        allow_pickle=False,
                    ) as label:
                        truth.append(label["pose_y"])
            if meta["ycb_ids"] != clip["objects"]:
                raise ValueError("unmatched object slots")
            for slot, target in enumerate(clip["objects"]):
                frozen = by_key.pop((sub, scene, cam, target))
                if shard_sha != frozen["action_sha256"] or frozen["status"] != "scored":
                    raise ValueError("unmatched ground truth")
                model = data / "models" / MODELS[target - 1] / "points.xyz"
                if checksum(model) != frozen["model_sha256"]:
                    raise ValueError("mesh changed")
                refs = [
                    np.vstack([ts[slot], [0, 0, 0, 1]]) if ts[slot].any() else None
                    for ts in truth
                ]
                mesh = np.loadtxt(model)
                rel = Path(sub) / scene / cam / f"{target}.json.gz"
                path = root / "results" / rel
                raw = json.loads(gzip.decompress(path.read_bytes()))
                if boot is None:
                    boot = raw["host_boot_sha256"]
                if not boot or boot != raw["host_boot_sha256"]:
                    raise ValueError("mixed local boots")
                if devices.setdefault("local", raw["gpu"]) != raw["gpu"]:
                    raise ValueError("mixed local GPUs")
                for k in (
                    "python_sources",
                    "metric_depth_prior",
                    "hand_landmarker_weights_sha256",
                    "flow_weights_sha256",
                ):
                    if raw["implementation"][k] != lock["workers"]["sdk-cuda"][k]:
                        raise ValueError(k)
                old = {}
                for tag, arm in (("candidate", "sdk-cuda"), ("control", "bundletrack")):
                    key = f"results/{tag}/{sub}--{scene}--{cam}/{target}.json.gz"
                    run = track(remote, key, frozen["trajectory_sha256"][arm])
                    verify_raw(old_lock, arm, run)
                    for k in (
                        "decoded_inputs_sha256",
                        "archive_sha256",
                        "frames",
                        "target",
                    ):
                        if run[k] != raw[k]:
                            raise ValueError(f"{arm} public packet differs: {k}")
                    if run["decoded_inputs_sha256"] != frozen["observation_sha256"]:
                        raise ValueError("changed decoded frames")
                    check_score(
                        independent_score(
                            [polar_so3(p) for p in run["poses"]], refs, mesh
                        ),
                        frozen[arm],
                    )
                    old[arm] = run["poses"]
                score = independent_score(
                    [polar_so3(p) for p in raw["poses"]], refs, mesh
                )
                local.add(path, arcname=str(rel))
                comparison = {
                    arm: {
                        "added": sum(
                            p is None and q is not None
                            for p, q in zip(poses, raw["poses"], strict=True)
                        ),
                        "removed": sum(
                            p is not None and q is None
                            for p, q in zip(poses, raw["poses"], strict=True)
                        ),
                        "revised": sum(
                            p is not None and q is not None and p != q
                            for p, q in zip(poses, raw["poses"], strict=True)
                        ),
                    }
                    for arm, poses in old.items()
                }
                rows.append(
                    {
                        "subject": sub,
                        "session": scene,
                        "camera": cam,
                        "target": target,
                        "grasped": slot == meta["ycb_grasp_ind"],
                        "candidate": dict(**score, trajectory_sha256=checksum(path)),
                        "raw_changes": comparison,
                    }
                )
    if by_key or len(rows) != 32:
        raise ValueError("incomplete output")
    save(out / "summary.json", {"rows": rows})
    save(
        out / "revisions.json",
        {"candidate": lock["sdk_revision"], "archived_sdk": old_lock["sdk_revision"]},
    )
    report = compare(out, native)
    save(out / "archived-native-accuracy.json", report)
    for name in ("replay.py", "assess.py", "run.sh"):
        shutil.copyfile(root / name, out / name)
    if dest.exists():
        raise FileExistsError(dest)
    out.rename(dest)
cohorts = [
    dex / ("local-dex-pairs-e88bf9c" + suffix)
    for suffix in ("-original", "", "-grasps", "-fresh", "-fifth", "-sixth")
]
save(dex / "pairs-e88bf9c-six-cohort-aggregate.json", combine(cohorts))
