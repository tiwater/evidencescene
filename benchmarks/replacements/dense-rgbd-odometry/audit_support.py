"""Check a published pose against depth-backed descriptor matches to frame zero."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from qualify import (
    ROOT,
    YCB_SPEC_BY_ID,
    default_paths,
    load_ycb_gt_poses,
    load_ycb_sequence_stems,
)
from experimental_views import (
    calibrated_crop,
    descriptors,
    lift,
    supported_depth,
    transform,
)


class InitialViewWitness:
    """Require depth-backed appearance agreement through at most three raw views."""

    def __init__(self, multiview=False):
        self.initial = None
        self.anchors = []
        self.multiview = multiview
        self.last_anchor = None

    def assess(self, gray, depth, mask, k, pose):
        self.last_anchor = None
        if pose is None:
            return False, 0
        support, z = supported_depth(mask, depth)
        if not support.any():
            return False, 0
        gray, support, z, k = calibrated_crop(gray, support, z, k)
        uv, desc = descriptors(gray, support)
        if desc is None or len(uv) < 8:
            return False, 0
        x, y = np.rint(uv).astype(int).T
        valid = z[y, x] > 0
        pts = lift(uv[valid], z[y[valid], x[valid]], k)
        uv, desc = uv[valid], desc[valid]
        if len(uv) < 8:
            return False, 0
        if self.initial is None:
            self.initial = (desc, transform(pts, np.linalg.inv(pose)), pose.copy(), 0)
            self.anchors.append(self.initial)
            return True, len(pts)
        bf = cv2.BFMatcher()
        best = 0
        for index, (original, src, anchor_pose, level) in enumerate(self.anchors):
            forward = bf.knnMatch(original, desc, k=2)
            back = bf.match(desc, original)
            pairs = [
                a
                for a, b in forward
                if a.distance < 0.72 * b.distance
                and back[a.trainIdx].trainIdx == a.queryIdx
            ]
            if len(pairs) < 8:
                continue
            obj = src[[m.queryIdx for m in pairs]]
            dst = pts[[m.trainIdx for m in pairs]]
            pix = uv[[m.trainIdx for m in pairs]]
            projected = transform(obj, pose)
            xy = (
                projected[:, :2] / np.maximum(0.01, projected[:, 2:]) * k.diagonal()[:2]
                + k[:2, 2]
            )
            ok = (np.linalg.norm(projected - dst, axis=1) < 0.008) & (
                np.linalg.norm(xy - pix, axis=1) < 4
            )
            cells = np.unique(np.floor(pix[ok] / 8).astype(int), axis=0)
            best = max(best, int(ok.sum()))
            if not (
                len(cells) >= 6
                and np.linalg.eigvalsh(np.cov(cells.T)).min() > 1.5
                and ok.sum() >= 8
                and ok.mean() >= 0.6
            ):
                continue
            self.last_anchor = index
            if (
                self.multiview
                and level < 2
                and len(self.anchors) < 24
                and ok.sum() >= 12
            ):
                from experimental_views import distance

                if min(distance(a[2], pose) for a in self.anchors) > 0.22:
                    self.anchors.append(
                        (
                            desc,
                            transform(pts, np.linalg.inv(pose)),
                            pose.copy(),
                            level + 1,
                        )
                    )
            return True, int(ok.sum())
        return False, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--multiview", action="store_true")
    args = parser.parse_args()
    meta = json.loads((args.trajectory / "score.json").read_text())
    paths = default_paths()
    s = YCB_SPEC_BY_ID[meta["sequence"]]
    d = paths["ycb_root"] / s.seq_id
    mask_dir = d / "gt_mask"
    reference = meta["masks"] == "reference"
    if not reference:
        mask_dir = (
            paths["prior_ycb_root"] / s.prior_p2p_gen / "masks"
            if s.prior_p2p_gen
            else paths["run_cache"] / "point2pose" / "ycb-gen" / s.seq_id / "masks"
        )
    cv2.setNumThreads(1)
    stems = load_ycb_sequence_stems(d)
    poses = json.load(gzip.open(args.trajectory / "poses.json.gz", "rt"))
    k = np.loadtxt(d / "cam_K.txt")
    witness = InitialViewWitness(args.multiview)
    flags = []
    for i, (pose, stem) in enumerate(zip(poses, stems, strict=True)):
        gray = cv2.cvtColor(
            cv2.imread(str(d / "rgb" / f"{stem}.png")), cv2.COLOR_BGR2GRAY
        )
        depth = cv2.imread(str(d / "depth" / f"{stem}.png"), -1) * 0.001
        raw = cv2.imread(
            str(mask_dir / (f"{stem}.png" if reference else f"{i:06d}.png")), -1
        )
        mask = (raw > 0) if raw is not None else np.zeros(gray.shape, bool)
        if mask.ndim == 3:
            mask = mask.any(axis=2)
        if i > 0 and witness.initial is None:
            flags.append((False, 0))
        else:
            flags.append(
                witness.assess(
                    gray, depth, mask, k, None if pose is None else np.array(pose)
                )
            )
    truth = load_ycb_gt_poses(d, stems)
    gauge = np.linalg.inv(poses[0]) @ truth[0]
    errors = []
    for i, (verified, count) in enumerate(flags):
        if verified and i:
            delta = (poses[i] @ gauge)[:3, :3].T @ truth[i][:3, :3]
            errors.append(
                np.rad2deg(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1)))
            )
    out = dict(
        verified=len(errors),
        denominator=len(poses) - 1,
        over90=int(np.sum(np.array(errors) > 90)),
        max_degrees=max(errors, default=None),
        flags=flags,
    )
    (
        args.trajectory
        / ("multiview-witness.json" if args.multiview else "initial-view-witness.json")
    ).write_text(json.dumps(out) + "\n")
    print(
        s.seq_id,
        meta["masks"],
        {k: v for k, v in out.items() if k != "flags"},
        flush=True,
    )


if __name__ == "__main__":
    main()
