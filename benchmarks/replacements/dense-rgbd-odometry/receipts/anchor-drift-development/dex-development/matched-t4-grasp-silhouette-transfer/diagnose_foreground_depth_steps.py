"""Evaluate local foreground-specific range evidence on the registered observation mask."""

import argparse, io, json, tarfile
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from scipy.spatial import cKDTree
import yaml
from score_dex_pair import MODELS


def ownership(mask, depth):
    """Require several target neighbors at this range and a depth step to measured exterior rays."""
    h, w = mask.shape
    y, x = np.nonzero(mask & (depth > 0))
    if not len(x):
        return x, y, np.zeros(0, dtype=bool)
    z = depth[y, x].astype(float)
    inside = np.zeros(len(x), int)
    outside = np.zeros(len(x), int)
    behind = np.zeros(len(x), int)
    same = np.zeros(len(x), int)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            if dx * dx + dy * dy > 25 or dx == dy == 0:
                continue
            iy, ix = y + dy, x + dx
            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            iy = np.clip(iy, 0, h - 1)
            ix = np.clip(ix, 0, w - 1)
            v = depth[iy, ix].astype(float)
            valid &= v > 0
            inside += valid & mask[iy, ix] & (abs(v - z) < 10)
            bg = valid & ~mask[iy, ix]
            outside += bg
            behind += bg & (v > z + 15)
            same += bg & (abs(v - z) < 10)
    return (
        x,
        y,
        (inside >= 4) & (outside >= 6) & (behind >= 0.70 * outside) & (same == 0),
    )


def evaluate(data):
    rows = []
    for clip in json.loads((data / "plan.json").read_text()):
        camera = clip["camera"]
        session = clip["session"]
        with (
            ZipFile(data / "inputs" / clip["filename"]) as z,
            tarfile.open(data / "data" / clip["subject"] / (session + ".tar")) as t,
        ):

            def decode(name):
                return cv2.imdecode(
                    np.frombuffer(z.read(name + "/000000.png"), np.uint8), -1
                )

            segmentation = decode("seg")
            depth = decode("depth")
            observations = []
            for i in range(12):

                def read(kind, ext):
                    return cv2.imdecode(
                        np.frombuffer(z.read(f"{kind}/{i:06d}.{ext}"), np.uint8), -1
                    )

                observations.append(
                    (
                        read("seg", "png"),
                        read("depth", "png"),
                        cv2.cvtColor(read("rgb", "jpg"), cv2.COLOR_BGR2GRAY).astype(
                            float
                        ),
                    )
                )
            intr = np.array(json.loads(z.read("camera.json"))["intrinsics"])
            meta = yaml.safe_load(t.extractfile("meta.yml"))
            with np.load(
                io.BytesIO(t.extractfile(camera + "/labels_000000.npz").read())
            ) as f:
                poses = f["pose_y"]
            for target in clip["objects"]:
                x, y, selected = ownership(segmentation == target, depth)
                row = dict(session=session, camera=camera, target=target)
                rows.append(row)
                mask = segmentation == target
                if not mask.any():
                    continue
                ranges = {}
                for labels, depth_now, gray in observations:
                    mask_now = labels == target
                    if (mask_now & mask).sum() / (
                        mask_now | mask
                    ).sum() < 0.90 or np.median(
                        abs(gray[mask] - observations[0][2][mask])
                    ) > 5:
                        break
                    ix, iy, valid = ownership(mask_now, depth_now)
                    valid &= mask[iy, ix] & (
                        abs(gray[iy, ix] - observations[0][2][iy, ix]) < 12
                    )
                    for u, v in zip(ix[valid], iy[valid]):
                        ranges.setdefault((u, v), []).append(depth_now[v, u])
                pose = poses[meta["ycb_ids"].index(target)]
                if not pose.any() or not len(x):
                    continue
                vertices = (
                    np.loadtxt(data / "models" / MODELS[target - 1] / "points.xyz")
                    @ pose[:, :3].T
                    + pose[:, 3]
                )
                px = vertices @ intr.T
                groups = cKDTree(px[:, :2] / px[:, 2:]).query_ball_point(
                    np.column_stack([x, y]), 1.0
                )
                expected = np.array(
                    [1000 * vertices[g, 2].min() if g else np.nan for g in groups]
                )
                for k, valid in [
                    ("all", np.isfinite(expected)),
                    ("foreground_step", np.isfinite(expected) & selected),
                ]:
                    e = np.abs(depth[y[valid], x[valid]] - expected[valid])
                    row[k] = dict(
                        count=len(e),
                        within10=int((e < 10).sum()),
                        p50_mm=float(np.median(e)) if len(e) else None,
                    )
                uv = np.asarray(
                    [
                        pt
                        for pt, values in ranges.items()
                        if max(values) - min(values) <= 12
                    ]
                )
                if len(uv):
                    values = [np.median(ranges[tuple(pt)]) for pt in uv]
                    neighbors = cKDTree(px[:, :2] / px[:, 2:]).query_ball_point(uv, 1.0)
                    good = np.asarray([bool(g) for g in neighbors])
                    e = np.array(
                        [
                            abs(v - 1000 * vertices[g, 2].min())
                            for v, g in zip(values, neighbors)
                            if g
                        ]
                    )
                    width = (
                        np.linalg.svd(uv[good] - uv[good].mean(0), compute_uv=False)
                        / np.sqrt(len(e))
                        if len(e) >= 2
                        else []
                    )
                    row["accumulated"] = dict(
                        count=len(e),
                        within10=int((e < 10).sum()),
                        p50_mm=float(np.median(e)) if len(e) else None,
                        p90_mm=float(np.percentile(e, 90)) if len(e) else None,
                        spatial_rms_pixels=np.asarray(width).tolist(),
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(evaluate(a.data), indent=2) + "\n")
