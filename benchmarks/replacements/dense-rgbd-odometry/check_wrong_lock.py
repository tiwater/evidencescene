"""Replay the previous ICP estimator and test the frozen appearance/depth check on the known wrong lock."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from qualify import default_paths, load_ycb_sequence_stems, load_ycb_gt_poses
from evidencescene.tracking._multiview_witness import InitialViewWitness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_checkout", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seq = default_paths()["ycb_root"] / "bleach0"
    old = (
        args.legacy_checkout.resolve()
        / "benchmarks/replacements/2026-11-27-frame-to-model-icp"
    )
    code = """import gzip,json,sys
from pathlib import Path
from eval_sequence import IcpTrackerConfig,_run_tracker
p,_,d=_run_tracker(Path(sys.argv[1]),201,IcpTrackerConfig(voxel_size_m=.004,integrate_every_n_frames=2,residual_mode='plane'))
with gzip.open(sys.argv[2],'wt') as f:json.dump(dict(poses=[None if m is None else m.tolist() for m in p],diagnostics=d),f)
"""
    legacy_path = args.out.resolve() / "icp-201.json.gz"
    subprocess.run(
        [sys.executable, "-c", code, str(seq), str(legacy_path)], cwd=old, check=True
    )
    cv2.setNumThreads(1)
    stems = load_ycb_sequence_stems(seq)
    gt = load_ycb_gt_poses(seq, stems)[:201]
    k = np.loadtxt(seq / "cam_K.txt")
    archive = Path(__file__).resolve().parent / "receipts"
    with gzip.open(legacy_path, "rt") as f:
        legacy = json.load(f)
    poses = {"icp": legacy["poses"]}
    for key in ("patches", "edges"):
        with gzip.open(archive / key / "reference/bleach0/poses.json.gz", "rt") as f:
            poses[key] = json.load(f)[:201]
    witnesses = {a: InitialViewWitness(multiview=True) for a in poses}
    data = {a: [] for a in poses}
    for i, stem in enumerate(stems[:201]):
        gray = cv2.cvtColor(
            cv2.imread(str(seq / "rgb" / f"{stem}.png")), cv2.COLOR_BGR2GRAY
        )
        depth = cv2.imread(str(seq / "depth" / f"{stem}.png"), -1) * 0.001
        mask = cv2.imread(str(seq / "gt_mask" / f"{stem}.png"), -1) > 0
        if mask.ndim == 3:
            mask = mask.any(2)
        for arm, rows in poses.items():
            p = np.asarray(rows[i]) if rows[i] is not None else None
            verified, _ = witnesses[arm].assess(gray, depth, mask, k, p)
            rotation = None
            if p is not None:
                r = (p @ np.linalg.inv(rows[0]) @ gt[0])[:3, :3].T @ gt[i][:3, :3]
                rotation = float(
                    np.rad2deg(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
                )
            data[arm].append((rotation, verified))
    out = {}
    for arm, arr in data.items():
        held = []
        last = poses[arm][0]
        gauge = np.linalg.inv(last) @ gt[0]
        for current, reference in zip(poses[arm], gt, strict=True):
            if current is not None:
                last = current
            delta = (last @ gauge)[:3, :3].T @ reference[:3, :3]
            held.append(
                float(np.rad2deg(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
            )
        out[arm] = {}
        for start, end in ((1, 140), (141, 160), (161, 200)):
            segment = arr[start : end + 1]
            errors = [r for r, _ in segment if r is not None]
            row = dict(
                frames=len(segment),
                available=len(errors),
                mean_rotation_deg=float(np.mean(errors)),
                above90=sum(r > 90 for r in errors),
                supported=sum(ok for _, ok in segment),
                supported_above90=sum(
                    ok and r > 90 for r, ok in segment if r is not None
                ),
            )
            row["mean_rotation_with_last_pose_on_missing_deg"] = float(
                np.mean(held[start : end + 1])
            )
            if arm == "icp":
                row["mean_inlier"] = float(
                    np.mean(
                        [
                            d["inlier_ratio"]
                            for d in legacy["diagnostics"][start : end + 1]
                        ]
                    )
                )
            out[arm][f"{start}-{end}"] = row
    out["legacy_source_sha256"] = hashlib.sha256(
        (
            args.legacy_checkout / "evidencescene/tracking/frame_to_model_icp.py"
        ).read_bytes()
    ).hexdigest()
    (args.out / "score.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
