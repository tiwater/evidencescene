"""Test bounded raw RGB-D keyframe odometry without an accumulated object map."""

import argparse
import gzip
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def observe(frame):
    gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.erode((frame.mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    return gray, mask, frame.depth_mm * 0.001


def points(uv, depths, intrinsics):
    return (
        np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(intrinsics).T
    ) * depths[:, None]


def register(anchor, current, intrinsics, engine):
    gray, mask, depth = anchor
    image, support, observed = current
    x, y, w, h = cv2.boundingRect(mask | support)
    x0, y0 = max(x - 12, 0), max(y - 12, 0)
    roi = np.s_[y0 : y + h + 12, x0 : x + w + 12]
    if min(gray[roi].shape) < 16:
        return None
    flow = engine.calc(
        np.ascontiguousarray(gray[roi]), np.ascontiguousarray(image[roi]), None
    )
    rows, cols = np.nonzero(mask[::3, ::3])
    u, v = 3 * cols, 3 * rows
    uv = np.column_stack((u, v))
    dest = uv + flow[v - y0, u - x0]
    ix, iy = np.rint(dest).astype(int).T
    keep = (ix >= 0) & (ix < image.shape[1]) & (iy >= 0) & (iy < image.shape[0])
    u, v, ix, iy, dest = (a[keep] for a in (u, v, ix, iy, dest))
    keep = (support[iy, ix] > 0) & (depth[v, u] > 0) & (observed[iy, ix] > 0)
    src = points(np.column_stack((u, v))[keep], depth[v, u][keep], intrinsics)
    dst = points(dest[keep], observed[iy, ix][keep], intrinsics)
    if len(src) < 30:
        return None
    selected = np.ones(len(src), dtype=bool)
    for cutoff in (0.025, 0.012, 0.007, None):
        a, b = src[selected], dst[selected]
        left, _, right = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        rot = right.T @ left.T
        if np.linalg.det(rot) < 0:
            right[-1] *= -1
            rot = right.T @ left.T
        shift = b.mean(0) - rot @ a.mean(0)
        if cutoff is not None:
            selected = np.linalg.norm(src @ rot.T + shift - dst, axis=1) < cutoff
            if selected.sum() < max(30, 0.4 * len(src)):
                return None
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, shift
    return pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluator", "sequence", "model", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--short-edge",
        action="store_true",
        help="Also try the last accepted raw view when the primary registration fails",
    )
    parser.add_argument(
        "--older-view",
        action="store_true",
        help="Check a second raw view before replacing an eight-frame anchor",
    )
    parser.add_argument("--landmark-views", action="store_true")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    if args.landmark_views:
        from landmark_views import LandmarkViews
        tracker = LandmarkViews(refine=args.direct, recover=args.recover)
    sys.path.insert(0, str(args.evaluator.resolve()))
    import eval_sequence as ev

    cv2.setNumThreads(1)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    poses, times = [], []
    older = None
    checked, corrected = 0, 0
    for i, frame in enumerate(ev.FolderRgbdSequenceReader(args.sequence)):
        start = perf_counter()
        if args.landmark_views:
            poses.append(tracker.update(frame))
            times.append(1000 * (perf_counter() - start))
            continue
        current = observe(frame)
        if i == 0:
            pose = np.eye(4)
        else:
            delta = register(anchor, current, frame.intrinsics, engine)
            pose = None if delta is None else delta @ base
            if pose is None and args.short_edge and last_frame != anchor_frame:
                short_delta = register(last, current, frame.intrinsics, engine)
                if short_delta is not None:
                    pose = short_delta @ last_pose
        if pose is not None and (i == 0 or i - anchor_frame >= 8):
            if args.older_view and older is not None:
                old_frame, old_pose = older
                direct = register(old_frame, current, frame.intrinsics, engine)
                if direct is not None:
                    checked += 1
                    alternate = direct @ old_pose
                    relative = alternate @ np.linalg.inv(pose)
                    angle = Rotation.from_matrix(relative[:3, :3]).magnitude()
                    if angle < np.deg2rad(8):
                        # Compare displacement at the observed object, away from the optical origin.
                        valid = (current[1] > 0) & (current[2] > 0)
                        ys, xs = np.nonzero(valid)
                        if len(xs):
                            center = np.median(
                                points(
                                    np.column_stack((xs, ys)),
                                    current[2][valid],
                                    frame.intrinsics,
                                ),
                                axis=0,
                            )
                            if (
                                np.linalg.norm(
                                    relative[:3, :3] @ center + relative[:3, 3] - center
                                )
                                < 0.012
                            ):
                                pose = alternate
                                corrected += 1
            if i and args.older_view:
                older = anchor, base
            anchor, base, anchor_frame = current, pose, i
        if args.short_edge and pose is not None:
            last, last_pose, last_frame = current, pose, i
        poses.append(pose)
        times.append(1000 * (perf_counter() - start))
    truth = ev._load_reference_poses(args.sequence / "annotated_poses", len(poses))
    score = ev._score(poses, truth, np.loadtxt(args.model), True)
    window = [
        np.rad2deg(
            Rotation.from_matrix(
                p[:3, :3].T @ t[:3, :3] @ truth[0][:3, :3].T
            ).magnitude()
        )
        for p, t in zip(poses[161:201], truth[161:201])
        if p is not None
    ]
    result = dict(
        landmark_views=args.landmark_views,
        direct=args.direct,
        recover=args.recover,
        short_edge=args.short_edge,
        older_view=args.older_view,
        checked=checked,
        corrected=corrected,
        sequence=args.sequence.name,
        score=score,
        window_published=len(window),
        window_over_90=sum(float(e) > 90 for e in window),
        p50_ms=np.median(times[1:]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    with gzip.open(args.output / "poses.json.gz", "wt") as f:
        json.dump([None if p is None else p.tolist() for p in poses], f)


if __name__ == "__main__":
    main()
