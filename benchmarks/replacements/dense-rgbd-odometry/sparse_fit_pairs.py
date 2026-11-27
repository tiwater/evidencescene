"""Evaluate sparse-only registered motion on fixed-stride YCB development pairs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "competitors/2026-11-21-public-suite")
)
from suite_common import (
    YCB_SPEC_BY_ID,
    default_paths,
    load_obj_vertices,
    load_ycb_gt_poses,
    load_ycb_sequence_stems,
)


# Import the frozen registration implementation named by the caller.
def run(name, tracker_class, condition, paths):
    seq = paths["ycb_root"] / name
    stems = load_ycb_sequence_stems(seq)
    k = np.loadtxt(seq / "cam_K.txt")
    rows = []

    def read(i):
        filename = stems[i] + ".png"
        gray = cv2.cvtColor(cv2.imread(str(seq / "rgb" / filename)), cv2.COLOR_BGR2GRAY)
        depth = cv2.imread(str(seq / "depth" / filename), -1) * 0.001
        mask = cv2.imread(str(seq / "gt_mask" / filename), -1)
        if mask.ndim == 3:
            mask = mask.any(2)
        support, depth = condition(mask > 0, depth)
        return gray, support, depth

    tracker = tracker_class()
    identity = np.eye(4)
    for start in range(0, len(stems), 100):
        anchor = tracker.make_view(*read(start), k, identity)
        for stride in (1, 15):
            end = start + stride
            if end >= len(stems):
                continue
            row = dict(start=start, end=end, pose=None, matches=0, match_sha256=None)
            rows.append(row)
            if anchor is None:
                continue
            current = read(end)
            src, uv, z = tracker.matches(anchor, identity, *current, k)
            digest = hashlib.sha256()
            for arr in (src, uv, z):
                digest.update(arr.tobytes())
            cv2.setRNGSeed(0)
            pose = tracker._fit(src, uv, z, k)
            row.update(
                matches=len(src),
                match_sha256=digest.hexdigest(),
                pose=None if pose is None else pose.tolist(),
            )

    truth = load_ycb_gt_poses(seq, stems)
    vertices = load_obj_vertices(
        paths["ycb_root"] / "models" / YCB_SPEC_BY_ID[name].mesh_relpath
    )
    for row in rows:
        row["add_mm"] = None
        if row["pose"] is not None:
            delta = row["pose"] @ truth[row["start"]] - truth[row["end"]]
            row["add_mm"] = float(
                np.linalg.norm(vertices @ delta[:3, :3].T + delta[:3, 3], axis=1).mean()
                * 1000
            )
    return dict(sequence=name, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from evidencescene.tracking import _multiview_registration as reg

    if args.source.resolve() not in Path(reg.__file__).resolve().parents:
        raise RuntimeError("wrong registration source")
    cv2.setNumThreads(1)
    rows = [
        run(n, reg.LandmarkViews, reg.supported_depth, default_paths())
        for n in sorted(YCB_SPEC_BY_ID)
    ]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
