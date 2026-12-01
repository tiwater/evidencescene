"""Replay and independently score three frozen SDKs on the registered next development actions."""

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from assess import full_score, sha
from audit_local_sdk_identity import expected_sources
from pack_dex_observations import color_intrinsics
from score_dex_pair import MODELS, image

BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
REVISIONS = dict(
    control="e88bf9c3c53f05f0616bd989955d21f869aa37ea",
    bearings="f477aa12f6874a9a2593c0737b02676ba48cc9c9",
    extent="1c2d339a206fc85ebcd77abc3e8dc15d848754a3",
    alternate="adb9c82c207364db3b1feccbf76cbd4a987b4a37",
    recovery="7c1601e159c0ca4b95d5cf8473f011f3e05fedd9",
    registration="d5bfc50fcde699e242d8a92a77152f78047d558a",
)


def roster(work):
    clips = json.loads((work / "plan.json").read_bytes())
    episodes = set()
    for clip in clips:
        sub, rec, cam = (clip[k] for k in ("subject", "session", "camera"))
        manifest = json.loads((work / "data" / sub / "manifest.json").read_bytes())
        if (
            sub not in ("20200709-subject-01", "20200813-subject-02")
            or manifest["cohort"] != "verified-range-transfer"
            or len(manifest["skipped_actions"]) != 13
            or rec not in manifest["actions"]
            or cam not in ("840412060917", "932122060861")
        ):
            raise ValueError("unregistered development action or camera")
        episodes.add((sub, rec, cam))
    if (
        len(clips) != 8
        or len(episodes) != 8
        or len({(s, r) for s, r, c in episodes}) != 4
    ):
        raise ValueError("incomplete development roster")
    return clips


def pinned_harness(work, repo):
    folder = work / "pinned-worker" / BENCH
    folder.mkdir(parents=True, exist_ok=True)
    for name in (
        "replay_dex_observations.py",
        "registered_replay_backend.py",
        "cache_dex_s0.py",
    ):
        data = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"ae3443c:{BENCH / name}"]
        )
        file = folder / name
        if file.exists() and file.read_bytes() != data:
            raise ValueError("staged replay worker differs from its pinned source")
        if not file.exists():
            file.write_bytes(data)
    return folder / "replay_dex_observations.py"


def run(work, repos):
    worker = pinned_harness(work, repos["control"])
    for arm, repo in repos.items():
        if subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip() != REVISIONS[arm] or subprocess.check_output(
            [
                "git",
                "-C",
                str(repo),
                "status",
                "--porcelain",
                "--",
                "evidencescene",
                str(BENCH),
            ]
        ):
            raise ValueError(f"wrong worker checkout for {arm}")
    for clip in roster(work):
        packet = work / "inputs" / clip["filename"]
        if not packet.stem.endswith(sha(packet)):
            raise ValueError("different observation packet")
        for target in clip["objects"]:
            name = (
                Path(clip["subject"])
                / clip["session"]
                / clip["camera"]
                / f"{target}.json.gz"
            )
            arms = list(repos)
            rotation = hashlib.sha256(str(name).encode()).digest()[0] % len(arms)
            for arm in arms[rotation:] + arms[:rotation]:
                dest = work / "trajectories" / arm / name
                if dest.exists():
                    json.loads(gzip.decompress(dest.read_bytes()))
                    continue
                repo = repos[arm]
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".pending")
                subprocess.run(
                    [
                        sys.executable,
                        str(worker),
                        str(packet),
                        "sdk-cuda",
                        str(target),
                        str(tmp),
                    ],
                    cwd=repo,
                    env=dict(
                        os.environ,
                        PYTHONPATH=str(repo)
                        + os.pathsep
                        + os.environ.get("PYTHONPATH", ""),
                    ),
                    check=True,
                )
                tmp.replace(dest)
            print("paired", name, flush=True)


def evaluate(work, repos, calibration, archive):
    rows = []
    harness = pinned_harness(work, repos["control"])
    workers = {
        a: expected_sources(repo, REVISIONS[a], harness) for a, repo in repos.items()
    }
    device = None
    with (
        archive.open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as saved,
    ):
        for clip in roster(work):
            sub, rec, cam = (clip[k] for k in ("subject", "session", "camera"))
            manifest = json.loads((work / "data" / sub / "manifest.json").read_bytes())
            shard = work / "data" / sub / (rec + ".tar")
            if sha(shard) != manifest["actions"][rec]:
                raise ValueError("action fingerprint mismatch")
            digest = sha(work / "inputs" / clip["filename"])
            k = np.asarray(color_intrinsics(calibration, cam), dtype=np.float64)
            with tarfile.open(shard) as tf:
                meta = yaml.safe_load(tf.extractfile("meta.yml"))
                if (
                    clip["objects"] != meta["ycb_ids"]
                    or clip["frames"] != meta["num_frames"]
                ):
                    raise ValueError("incorrect public roster")
                for slot, target in enumerate(clip["objects"]):
                    refs = []
                    decoded = hashlib.sha256(k.tobytes())
                    for i in range(clip["frames"]):
                        stem = f"{i:06d}"
                        rgb = cv2.cvtColor(
                            image(tf, f"{cam}/color_{stem}.jpg", cv2.IMREAD_COLOR),
                            cv2.COLOR_BGR2RGB,
                        )
                        depth = image(
                            tf,
                            f"{cam}/aligned_depth_to_color_{stem}.png",
                            cv2.IMREAD_UNCHANGED,
                        )
                        with np.load(
                            io.BytesIO(
                                tf.extractfile(f"{cam}/labels_{stem}.npz").read()
                            )
                        ) as labels:
                            mask = labels["seg"] == target
                            pose = labels["pose_y"][slot]
                        h = hashlib.sha256(stem.encode())
                        for buf in (rgb, depth, mask):
                            h.update(buf)
                        decoded.update(h.digest())
                        refs.append(
                            np.vstack((pose, [0, 0, 0, 1])) if pose.any() else None
                        )
                    model = work / "models" / MODELS[target - 1] / "points.xyz"
                    points = np.loadtxt(model)
                    scores = {}
                    for arm in repos:
                        name = Path(arm) / sub / rec / cam / f"{target}.json.gz"
                        file = work / "trajectories" / name
                        blob = file.read_bytes()
                        r = json.loads(gzip.decompress(blob))
                        if (
                            r["target"] != target
                            or r["frames"] != clip["frames"]
                            or r["archive_sha256"] != digest
                            or r["decoded_inputs_sha256"] != decoded.hexdigest()
                            or r["implementation"]["python_sources"] != workers[arm]
                            or r["backend"] != "sdk-cuda"
                        ):
                            raise ValueError(
                                "worker source, sensor stream or target changed"
                            )
                        identities = r["implementation"]
                        if not all(
                            identities.get(key)
                            for key in (
                                "metric_depth_prior",
                                "flow_weights_sha256",
                                "hand_landmarker_weights_sha256",
                            )
                        ):
                            raise ValueError(
                                "missing depth, optical-flow or hand-model fingerprint"
                            )
                        identity = [
                            r["gpu"],
                            r["host_boot_sha256"],
                            {
                                key: v
                                for key, v in r["implementation"].items()
                                if key != "python_sources"
                            },
                        ]
                        if device is None:
                            device = identity
                        if device != identity:
                            raise ValueError("device, weights, runtime or boot changed")
                        scores[arm] = dict(
                            **full_score(r["poses"], refs, points),
                            trajectory_sha256=sha(file),
                        )
                        member = tarfile.TarInfo(str(name))
                        member.size = len(blob)
                        saved.addfile(member, io.BytesIO(blob))
                    rows.append(
                        dict(
                            subject=sub,
                            recording=rec,
                            camera=cam,
                            target=target,
                            grasped=slot == meta["ycb_grasp_ind"],
                            source_sha256=sha(shard),
                            model_sha256=sha(model),
                            packet_sha256=digest,
                            decoded_sha256=decoded.hexdigest(),
                            scores=scores,
                        )
                    )
    reports = {}
    for subset, group in (
        ("all", rows),
        ("grasped", [r for r in rows if r["grasped"]]),
    ):
        episodes = sorted({(r["subject"], r["recording"]) for r in group})
        reports[subset] = {}
        for arm in repos:
            cases = []
            for sub, rec in episodes:
                scores = [
                    r["scores"][arm]
                    for r in group
                    if r["subject"] == sub
                    and r["recording"] == rec
                    and r["scores"][arm]["denominator"]
                ]
                cases.append(
                    dict(
                        subject=sub,
                        recording=rec,
                        auc=float(np.mean([s["auc"] for s in scores]))
                        if scores
                        else None,
                        **{
                            k: sum(s[k] for s in scores)
                            for k in ("published", "denominator", "over90")
                        },
                    )
                )
            eligible = [c["auc"] for c in cases if c["auc"] is not None]
            reports[subset][arm] = dict(
                mean_recording_auc=float(np.mean(eligible)) if eligible else None,
                recordings=cases,
            )
    return dict(
        revisions={a: REVISIONS[a] for a in repos},
        worker=device,
        reports=reports,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "score"))
    p.add_argument("work", type=Path)
    for arm in REVISIONS:
        p.add_argument("--" + arm, type=Path, required=(arm in ("control", "bearings", "extent")))
    p.add_argument("--calibration", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    repos = {k: getattr(args, k) for k in REVISIONS if getattr(args, k) is not None}
    if args.mode == "run":
        run(args.work, repos)
    else:
        print(
            json.dumps(
                evaluate(args.work, repos, args.calibration, args.archive),
                indent=2,
                allow_nan=False,
            )
        )
