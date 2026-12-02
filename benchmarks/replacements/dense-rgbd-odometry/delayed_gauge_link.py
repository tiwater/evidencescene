"""Development replay of a causal link from first-visible RGB to later metric initialization."""

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def correspondences(first, first_mask, image, mask, depth_mm, k, sampling):
    """Match measured depth samples to the initial image using bidirectional flow."""
    usable = (mask & (depth_mm > 0)).astype(np.uint8)
    available = cv2.erode(usable, np.ones((3, 3), np.uint8))
    if sampling != "complete_patch":
        available = usable & cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    features = cv2.goodFeaturesToTrack(image, 600, 0.005, 3, mask=available)
    if features is None or len(features) < 16:
        return None
    opts = dict(winSize=(21, 21), maxLevel=3)
    xy = features[:, 0]
    uv, fw, _ = cv2.calcOpticalFlowPyrLK(image, first, xy, None, **opts)
    back, bw, _ = cv2.calcOpticalFlowPyrLK(first, image, uv, None, **opts)
    u, v = uv.round().astype(int).T
    h, w = image.shape
    keep = (fw[:, 0] > 0) & (bw[:, 0] > 0) & (np.linalg.norm(back - xy, axis=1) < 0.8)
    keep &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    keep &= first_mask[v.clip(0, h - 1), u.clip(0, w - 1)]
    uv, xy = uv[keep], xy[keep]
    x, y = xy.round().astype(int).T
    z = depth_mm[y, x].astype(float) * 0.001
    xyz = (
        np.column_stack(((xy - k[:2, 2]) / k.diagonal()[:2], np.ones(len(z))))
        * z[:, None]
    )
    return xyz, uv, xy


def fit(xyz, uv, grid, k):
    cells = np.floor(grid / 8).astype(int)
    test = cells.sum(axis=1) % 2 == 0
    train = ~test
    if train.sum() < 8 or len(np.unique(cells[test], axis=0)) < 4:
        return None
    ok, r, t, inliers = cv2.solvePnPRansac(
        xyz[train],
        uv[train],
        k,
        None,
        iterationsCount=120,
        reprojectionError=2,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 8:
        return None
    idx = np.flatnonzero(train)[inliers.ravel()]
    r, t = cv2.solvePnPRefineLM(xyz[idx], uv[idx], k, None, r, t)
    rotation = cv2.Rodrigues(r)[0]
    p = xyz[test] @ rotation.T + t.ravel()
    prediction = p[:, :2] / np.maximum(0.001, p[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
    valid = (p[:, 2] > 0) & (np.linalg.norm(prediction - uv[test], axis=1) < 2)
    if valid.mean() < 0.8 or len(np.unique(cells[test][valid], axis=0)) < 4:
        return None
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, t.ravel()
    return pose


def replay(inputs, control, sampling):
    results = []
    for path in sorted(control.glob("*/*.json.gz")):
        row = json.loads(gzip.decompress(path.read_bytes()))
        start = row["first_visible"]
        later = next((i for i, p in enumerate(row["poses"]) if p is not None), None)
        if start is None or later is None or later == start:
            continue
        name, scene = row["object"], row["scene"]
        folder = inputs / scene
        obj = json.loads((folder / "_object_settings.json").read_text())[
            "exported_objects"
        ]
        label = next(o["segmentation_class_id"] for o in obj if o["class"] == name)
        intr = json.loads((folder / "_camera_settings.json").read_text())[
            "camera_settings"
        ][0]["intrinsic_settings"]
        k = np.array(
            [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.0]]
        )

        def obs(i):
            with Image.open(folder / f"{i:06d}.jpg") as img:
                gray = np.array(img.convert("L"))
            with Image.open(folder / f"{i:06d}.seg.png") as seg:
                mask = np.asarray(seg) == label
            return gray, mask

        first = obs(start)
        end = min(len(row["poses"]) - 1, later + (7 if sampling == "pooled" else 0))
        matches = []
        cv2.setRNGSeed(0)
        for i in range(later, end + 1):
            if row["poses"][i] is None:
                continue
            with Image.open(folder / f"{i:06d}.depth.png") as d:
                mm = np.rint(np.asarray(d, dtype=float) / 10).astype(np.uint16)
            pairs = correspondences(*first, *obs(i), mm, k, sampling)
            if pairs is not None:
                xyz, uv, xy = pairs
                transform = np.array(row["poses"][later]) @ np.linalg.inv(
                    row["poses"][i]
                )
                matches.append((xyz @ transform[:3, :3].T + transform[:3, 3], uv, xy))
        link = None
        if matches:
            xyz, uv, grid = map(np.concatenate, zip(*matches))
            if sampling == "pooled":
                # Limit repeated observations of one image location to one vote.
                _, inverse = np.unique(
                    np.floor(uv / 2).astype(int), axis=0, return_inverse=True
                )
                xyz = (
                    np.array(
                        [
                            np.median(xyz[inverse == j], axis=0)
                            for j in range(inverse.max() + 1)
                        ]
                    )
                    if len(xyz)
                    else xyz
                )
                uv = (
                    np.array(
                        [
                            np.median(uv[inverse == j], axis=0)
                            for j in range(inverse.max() + 1)
                        ]
                    )
                    if len(uv)
                    else uv
                )
                grid = uv
            link = fit(xyz, uv, grid, k)
        results.append(
            dict(
                sampling=sampling,
                scene=scene,
                object=name,
                start=start,
                metric_frame=later,
                available_at=end,
                first_from_metric=None if link is None else link.tolist(),
            )
        )
    return results


def score(truth, rows):
    for row in rows:
        if row["first_from_metric"] is None:
            continue

        def pose(i):
            objs = json.loads((truth / row["scene"] / f"{i:06d}.json").read_text())[
                "objects"
            ]
            o = next(o for o in objs if o["class"] == row["object"])
            p = np.array(o["pose_transform_permuted"]).T.copy()
            p[:3, 3] /= 100
            return p

        a, b = pose(row["start"]), pose(row["metric_frame"])
        for method, p in (
            ("link", np.array(row["first_from_metric"])),
            ("identity", np.eye(4)),
        ):
            estimate = p @ b
            row[method + "_origin_mm"] = float(
                np.linalg.norm(estimate[:3, 3] - a[:3, 3]) * 1000
            )
            row[method + "_rotation_deg"] = float(
                np.rad2deg(
                    np.arccos(
                        np.clip(
                            (np.trace(estimate[:3, :3].T @ a[:3, :3]) - 1) / 2, -1, 1
                        )
                    )
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, args in (
        ("replay", ("inputs", "control", "output")),
        ("score", ("truth", "links", "output")),
    ):
        sub = subs.add_parser(name)
        for arg in args:
            sub.add_argument(arg, type=Path)
    parser.add_argument(
        "--sampling",
        choices=["complete_patch", "measured_pixels", "pooled"],
        default="complete_patch",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = (
        replay(args.inputs, args.control, args.sampling)
        if args.command == "replay"
        else score(args.truth, json.loads(args.links.read_bytes()))
    )
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
