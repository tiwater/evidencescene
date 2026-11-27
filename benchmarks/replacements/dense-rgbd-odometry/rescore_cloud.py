"""Verify and independently rescore a same-host resources run against the registered YCB annotations."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from qualify import (
    default_paths,
    load_ycb_sequence_stems,
    load_ycb_gt_poses,
    load_obj_vertices,
    polar_so3,
    score,
    YCB_SPEC_BY_ID,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--arms",
        nargs="+",
        default=("candidate", "edge", "bundletrack"),
        choices=("candidate", "edge", "edge-cuda", "bundletrack"),
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    report = {}
    paths = default_paths()
    for arm in args.arms:
        resource = json.loads((args.results / f"{arm}-resource.json").read_text())
        seq = resource["input_sequence"]
        folder = paths["ycb_root"] / seq
        stems = load_ycb_sequence_stems(folder)
        truth = load_ycb_gt_poses(folder, stems)
        model = paths["ycb_root"] / "models" / YCB_SPEC_BY_ID[seq].mesh_relpath
        vertices = load_obj_vertices(model)
        raw = (args.results / f"{arm}-poses.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != resource["poses_sha256"]:
            raise ValueError(f"{arm} pose checksum mismatch")
        rows = json.loads(raw)
        if len(rows) != resource["frames"] or [r["timestamp_ns"] for r in rows] != list(
            map(int, stems)
        ):
            raise ValueError(f"{arm} frame identity mismatch")
        poses = [
            polar_so3(r["pose"])
            if r["status"] == "candidate" and r["pose"] is not None
            else None
            for r in rows
        ]
        stats = score(poses, truth, vertices)
        report[arm] = dict(
            resource=resource,
            trajectory=stats,
            model_digest=hashlib.sha256(model.read_bytes()).hexdigest(),
        )
        (args.out / f"{arm}-poses.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    (args.out / "paired-score.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
