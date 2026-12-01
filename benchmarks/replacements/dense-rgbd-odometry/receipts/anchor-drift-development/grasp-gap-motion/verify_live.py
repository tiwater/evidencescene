"""Audit the live bounded SDK recovery against its original opened observations and pose history."""

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "depth-intervention"))
from assess import BENCH, full_score, sha
from audit_local_sdk_identity import expected_sources
from diagnose_dex_native_only import measure
from qualify import polar_so3
from score_dex_pair import MODELS
from transfer_reentry import COHORTS

REVISION = "f477aa12f6874a9a2593c0737b02676ba48cc9c9"
FOCUSED = {
    ("20200813_154029", "839512060362", 7),
    ("20200813_155058", "840412060917", 18),
    ("20200813_155356", "840412060917", 20),
    ("20200813_154808", "836212060125", 5),
    ("20200813_154808", "836212060125", 17),
    ("20200813_154335", "932122062010", 15),
}


def audit(cache, work, output):
    repo = BENCH.parents[2]
    result = []
    with (
        output.open("wb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as saved,
    ):
        for suffix, folder in COHORTS.items():
            src = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
            ref = (
                src.parent
                / json.loads((src / "archived-native-accuracy.json").read_bytes())[
                    "native_receipt"
                ]
            )
            native = {
                (r["session"], r["camera"], r["target"]): r
                for r in json.loads((ref / "rows.json").read_bytes())
            }
            packet_info = {
                (r["session"], r["camera"]): r
                for r in json.loads((cache / folder / "plan.json").read_bytes())
            }
            mode = "normal" if suffix == "-sixth" else "diagnostic"
            sources = expected_sources(
                repo,
                REVISION,
                work / mode / BENCH.relative_to(repo) / "replay_dex_observations.py",
            )
            with tarfile.open(src / "candidate-tracks.tar.gz") as tf:
                for row in json.loads((src / "summary.json").read_bytes())["rows"]:
                    s, rec, cam, obj = (
                        row[k] for k in ("subject", "session", "camera", "target")
                    )
                    if (rec, cam, obj) not in FOCUSED:
                        continue
                    entry = native[rec, cam, obj]
                    name = f"{s}/{rec}/{cam}/{obj}.json.gz"
                    olddata = tf.extractfile(name).read()
                    if (
                        hashlib.sha256(olddata).hexdigest()
                        != row["candidate"]["trajectory_sha256"]
                    ):
                        raise ValueError("original SDK trajectory mismatch")
                    old = json.loads(gzip.decompress(olddata))
                    blob = (work / "trajectories" / name).read_bytes()
                    new = json.loads(gzip.decompress(blob))
                    for key in (
                        "gpu",
                        "host_boot_sha256",
                        "backend",
                        "frames",
                        "decoded_inputs_sha256",
                        "archive_sha256",
                        "target",
                    ):
                        if new[key] != old[key]:
                            raise ValueError(f"unpaired {key}")
                    if (
                        new["implementation"]
                        != {**old["implementation"], "python_sources": sources}
                        or sources["replay_dex_observations.py"]
                        != old["implementation"]["python_sources"][
                            "replay_dex_observations.py"
                        ]
                    ):
                        raise ValueError("unexpected worker change")
                    info = packet_info[rec, cam]
                    if (
                        info["subject"] != s
                        or sha(cache / folder / "inputs" / info["filename"])
                        != new["archive_sha256"]
                    ):
                        raise ValueError("different source packet")
                    mesh = cache / folder / "models" / MODELS[obj - 1] / "points.xyz"
                    shard = cache / folder / "data" / s / (rec + ".tar")
                    if (
                        sha(mesh) != entry["model_sha256"]
                        or sha(shard) != entry["action_sha256"]
                    ):
                        raise ValueError("new scoring assets")
                    points = np.loadtxt(mesh)
                    truth = []
                    with tarfile.open(shard) as arc:
                        slot = yaml.safe_load(arc.extractfile("meta.yml"))[
                            "ycb_ids"
                        ].index(obj)
                        for i in range(info["frames"]):
                            with np.load(
                                io.BytesIO(
                                    arc.extractfile(f"{cam}/labels_{i:06d}.npz").read()
                                )
                            ) as lab:
                                value = lab["pose_y"][slot]
                            truth.append(
                                np.vstack([value, [0, 0, 0, 1]])
                                if value.any()
                                else None
                            )
                    baseline = full_score(old["poses"], truth, points)
                    actual = full_score(new["poses"], truth, points)
                    if any(
                        abs(baseline[k] - row["candidate"][k]) > 1e-10
                        for k in ("auc", "published", "over90", "denominator")
                    ):
                        raise ValueError("original score disagrees")
                    added = []
                    changed = []
                    for i, (a, b) in enumerate(
                        zip(old["poses"], new["poses"], strict=True)
                    ):
                        if a is None and b is not None:
                            added.append(i)
                        elif a != b:
                            changed.append(i)
                    evidence = {
                        s["frame"]: s["temporal"]
                        for s in new.get("pose_checks", [])
                        if (s.get("temporal") or {}).get("method")
                        == "temporal_foreground_bearings"
                    }
                    if set(added) != set(evidence):
                        raise ValueError("missing evidence for supplemental pose")
                    for i in added:
                        checks = evidence[i]
                        if (
                            not checks["source_hashes"]
                            or len(checks["source_hashes"]) > 12
                            or min(checks["checked_fractions"]) < 0.8
                            or checks["fold_angle_deg"] > 12
                            or checks["fold_offset_m"] > 0.015
                        ):
                            raise ValueError("unsupported live recovery")
                    addition_errors = []
                    if added and new["poses"][0] is not None:
                        gauge = np.linalg.solve(polar_so3(new["poses"][0]), truth[0])
                        center = np.r_[points.mean(axis=0), 1.0]
                        axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
                        for i in added:
                            if truth[i] is not None:
                                physical = measure(
                                    polar_so3(new["poses"][i]) @ gauge,
                                    polar_so3(truth[i]),
                                    points,
                                    center,
                                    axis,
                                )
                                addition_errors.append({"frame": i, **physical})
                    tarentry = tarfile.TarInfo(name)
                    tarentry.size = len(blob)
                    saved.addfile(tarentry, io.BytesIO(blob))
                    result.append(
                        {
                            "name": name,
                            "raw_sha256": hashlib.sha256(blob).hexdigest(),
                            "original_sha256": row["candidate"]["trajectory_sha256"],
                            "original": baseline,
                            "candidate": actual,
                            "added": added,
                            "addition_errors": addition_errors,
                            "changed_prior_outputs": changed,
                        }
                    )
    if len(result) != len(FOCUSED):
        raise ValueError("incomplete focused study")
    return {"revision": REVISION, "rows": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "work", "output"):
        p.add_argument(arg, type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2, allow_nan=False))
