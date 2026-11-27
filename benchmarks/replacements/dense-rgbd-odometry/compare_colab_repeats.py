"""Rescore the archived T4 bleach0 repeats in a common frame-zero object gauge."""

import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from qualify import (
    YCB_SPEC_BY_ID,
    default_paths,
    load_obj_vertices,
    load_ycb_gt_poses,
    load_ycb_sequence_stems,
    polar_so3,
    score,
)
from evidencescene.metrics import compute_trajectory_determinism_spread


def compare():
    paths = default_paths()
    source = paths["ycb_root"] / "bleach0"
    stems = load_ycb_sequence_stems(source)
    truth = load_ycb_gt_poses(source, stems)
    mesh = paths["ycb_root"] / "models" / YCB_SPEC_BY_ID["bleach0"].mesh_relpath
    vertices = load_obj_vertices(mesh)
    mesh_sha = hashlib.sha256(mesh.read_bytes()).hexdigest()
    receipts = Path(__file__).parent / "receipts"
    native = json.loads((receipts / "colab-t4/native-build.json").read_bytes())[
        "artifact_sha256"
    ]
    for campaign in ("colab-cuda", "colab-cracker"):
        lines = (receipts / campaign / "native.sha256").read_text().splitlines()
        digests = {
            Path(name).name: digest for digest, name in (l.split() for l in lines)
        }
        if digests != native:
            raise ValueError(f"Native binary checksums differ for {campaign}")
    folders = ["colab-t4", "colab-cuda", "colab-ycb-suite/reference/bleach0"]
    results = {}
    for arm in ("edge", "edge-cuda", "bundletrack"):
        aligned, observations, runs = [], [], {}
        for folder in folders:
            root = receipts / folder
            report = json.loads((root / "paired-score.json").read_bytes())
            if arm not in report:
                continue
            row = report[arm]
            resource = row["resource"]
            if (
                resource["input_sequence"] != "bleach0"
                or row["model_digest"] != mesh_sha
            ):
                raise ValueError(f"sequence or mesh mismatch at {root}")
            raw = gzip.decompress((root / (arm + "-poses.json.gz")).read_bytes())
            if hashlib.sha256(raw).hexdigest() != resource["poses_sha256"]:
                raise ValueError(f"changed trajectory at {root}")
            frames = json.loads(raw)
            if [r["timestamp_ns"] for r in frames] != list(map(int, stems)):
                raise ValueError(f"frame mismatch at {root}")
            ret = [(r["status"], r["pose"]) for r in frames]
            poses = [
                polar_so3(p) if status == "candidate" else None for status, p in ret
            ]
            measured = score(poses, truth, vertices)
            for k, v in measured.items():
                if not np.isclose(row["trajectory"][k], v, atol=1e-10, rtol=0):
                    raise ValueError(f"rescore mismatch at {root}/{arm}/{k}")
            gauge = np.linalg.solve(poses[0], truth[0])
            aligned.append([p @ gauge if p is not None else None for p in poses[1:]])
            observations.append(ret)
            runs[folder] = dict(
                auc=measured["auc"],
                published=measured["published"],
                gpu=resource["gpu"],
                poses_sha256=resource["poses_sha256"],
            )
        if len({r["gpu"] for r in runs.values()}) != 1:
            raise ValueError("GPU models or driver versions differ")
        auc = [r["auc"] for r in runs.values()]
        results[arm] = dict(
            runs=runs,
            observed_auc_range=max(auc) - min(auc),
            identical_status_and_pose_frames_including_initial=sum(
                all(r == frame[0] for r in frame)
                for frame in zip(*observations, strict=True)
            ),
            spread_after_initial=asdict(compute_trajectory_determinism_spread(aligned)),
        )
    return results


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
