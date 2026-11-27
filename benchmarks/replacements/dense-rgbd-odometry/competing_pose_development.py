"""Challenge archived CUDA poses on fixed-stride pairs from the nine development recordings."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from competing_pose_probe import assess
from qualify import (
    YCB_SPEC_BY_ID,
    default_paths,
    load_obj_vertices,
    load_ycb_sequence_stems,
    load_ycb_gt_poses,
)


def run(name, receipts, paths):
    seq = paths["ycb_root"] / name
    stems = load_ycb_sequence_stems(seq)
    k = np.loadtxt(seq / "cam_K.txt")
    control = receipts / "sdk-cuda-edges" / "reference" / name / "poses.json.gz"
    poses = json.loads(gzip.decompress(control.read_bytes()))
    assert len(poses) == len(stems)
    rows = []

    def read(i):
        stem = stems[i] + ".png"
        rgb = cv2.imread(str(seq / "rgb" / stem))
        z = cv2.imread(str(seq / "depth" / stem), -1)
        mask = cv2.imread(str(seq / "gt_mask" / stem), -1) > 0
        if mask.ndim == 3:
            mask = mask.any(2)
        return cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), z * 0.001, mask

    for start in range(0, len(poses), 100):
        anchor = read(start)
        for delta in (1, 15):
            end = start + delta
            if end >= len(poses):
                continue
            current = read(end)
            digest = hashlib.sha256(k.tobytes())
            for frame in (anchor, current):
                for arr in frame:
                    digest.update(arr)
            out = dict(start=start, end=end, input_sha256=digest.hexdigest(), pose=None)
            rows.append(out)
            if poses[start] is None or poses[end] is None:
                out["status"] = "missing_primary"
                continue
            raw = np.asarray(poses[start])
            primary = poses[end] @ np.linalg.inv(raw)
            tic = perf_counter()
            pose, status, count = assess(anchor, current, k, primary)
            out.update(
                status=status, proposals=count, probe_ms=(perf_counter() - tic) * 1000
            )
            if pose is not None:
                out["pose"] = (pose @ raw).tolist()

    # Labels enter only after every candidate has been generated.
    gt = load_ycb_gt_poses(seq, stems)
    mesh = paths["ycb_root"] / "models" / YCB_SPEC_BY_ID[name].mesh_relpath
    vertices = load_obj_vertices(mesh)
    gauge = np.linalg.inv(poses[0]) @ gt[0]
    for row in rows:
        i = row["end"]
        for key, p in (("primary", poses[i]), ("probe", row["pose"])):
            if p is None:
                row[key + "_add_mm"] = None
                continue
            difference = p @ gauge - gt[i]
            row[key + "_add_mm"] = float(
                1000
                * np.linalg.norm(
                    vertices @ difference[:3, :3].T + difference[:3, 3], axis=1
                ).mean()
            )
    return dict(
        sequence=name,
        control_sha256=hashlib.sha256(control.read_bytes()).hexdigest(),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    receipts = Path(__file__).parent / "receipts"
    rows = [run(name, receipts, default_paths()) for name in sorted(YCB_SPEC_BY_ID)]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
