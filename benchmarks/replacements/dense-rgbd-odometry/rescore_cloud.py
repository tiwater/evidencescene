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
    resources = {
        arm: json.loads((args.results / f"{arm}-resource.json").read_text())
        for arm in args.arms
    }
    if len(resources) != len(args.arms):
        raise ValueError("duplicate arm")
    for field in (
        "input_sequence",
        "gpu",
        "host_cpu",
        "frames",
        "decoded_inputs_sha256",
        "host_boot_sha256",
    ):
        if len({r.get(field) for r in resources.values()}) != 1:
            raise ValueError(f"unpaired cloud runs: inconsistent {field}")
    modes = {r.get("mask_mode", "reference") for r in resources.values()}
    if len(modes) != 1:
        raise ValueError("unpaired mask modes")
    mode = modes.pop()
    for arm in args.arms:
        resource = resources[arm]
        if resource.get("arm", arm) != arm:
            raise ValueError(f"unexpected resource arm for {arm}")
        seq = resource["input_sequence"]
        folder = paths["ycb_root"] / seq
        stems = load_ycb_sequence_stems(folder)
        if resource.get("decoded_inputs_sha256") and not report:
            import cv2
            import numpy as np
            from suite_common import (
                hash_ycb_observation,
                ycb_mask_folder,
                read_ycb_mask,
            )

            digest = hashlib.sha256(np.loadtxt(folder / "cam_K.txt").tobytes())
            mask_folder = ycb_mask_folder(paths, seq, mode)
            for i, stem in enumerate(stems):
                name = stem + ".png"
                rgb = cv2.cvtColor(
                    cv2.imread(str(folder / "rgb" / name)), cv2.COLOR_BGR2RGB
                )
                depth = cv2.imread(str(folder / "depth" / name), -1)
                mask = read_ycb_mask(mask_folder, mode, i, stem, depth.shape)
                hash_ycb_observation(digest, stem, rgb, depth, mask)
            if digest.hexdigest() != resource["decoded_inputs_sha256"]:
                raise ValueError(
                    "decoded cloud inputs differ from local scoring inputs"
                )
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
