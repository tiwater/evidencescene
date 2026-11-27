"""Score relative motion between published poses at multiple temporal separations."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from qualify import (
    YCB_SPEC_BY_ID,
    default_paths,
    load_obj_vertices,
    load_ycb_gt_poses,
    load_ycb_sequence_stems,
)


def score(poses, gt, vertices, lag):
    values = []
    for i in range(0, len(poses) - lag, 10):
        j = i + lag
        if poses[i] is None or poses[j] is None:
            values.append(None)
            continue
        rel = poses[j] @ np.linalg.inv(poses[i])
        delta = rel @ gt[i] - gt[j]
        values.append(
            float(
                1000
                * np.linalg.norm(
                    vertices @ delta[:3, :3].T + delta[:3, 3], axis=1
                ).mean()
            )
        )
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="root of the candidate replay")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    paths = default_paths()
    control = Path(__file__).parent / "receipts/sdk-cuda-edges"
    output = []
    for path in sorted(args.trial.glob("*/*/score.json")):
        group, name, _ = path.relative_to(args.trial).parts
        if group not in ("reference", "generated"):
            continue
        folder = paths["ycb_root"] / name
        gt = load_ycb_gt_poses(folder, load_ycb_sequence_stems(folder))
        vertices = load_obj_vertices(
            paths["ycb_root"] / "models" / YCB_SPEC_BY_ID[name].mesh_relpath
        )
        for arm, root in (("control", control), ("candidate", args.trial)):
            poses = json.loads(
                gzip.decompress((root / group / name / "poses.json.gz").read_bytes())
            )
            if len(poses) != len(gt):
                raise ValueError(f"incomplete {name} {arm}")
            for lag in (1, 15, 60, 150):
                output.append(
                    dict(
                        arm=arm,
                        group=group,
                        sequence=name,
                        lag=lag,
                        step=10,
                        relative_add_mm=score(poses, gt, vertices, lag),
                    )
                )
    args.out.write_bytes(
        gzip.compress(
            json.dumps(output, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
