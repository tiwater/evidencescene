"""Test whether a surrounding support plane explains a thin, measured foreground at initialization."""

import argparse
import io
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree
from score_dex_pair import MODELS


def points(x, y, z, k):
    return np.column_stack(
        ((x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z)
    )


def measured_plane(mask, depth, k):
    m = mask.astype(np.uint8)
    ring = (cv2.dilate(m, np.ones((27, 27), np.uint8)) > 0) & (
        cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0
    )
    y, x = np.nonzero(ring & (depth > 0))
    if len(x) < 100:
        return None
    idx = np.linspace(0, len(x) - 1, min(900, len(x)), dtype=int)
    sample = points(x[idx], y[idx], depth[y[idx], x[idx]] * 0.001, k)
    rng = np.random.default_rng(3101)
    triples = sample[rng.integers(len(sample), size=(192, 3))]
    n = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    norm = np.linalg.norm(n, axis=1)
    valid = norm > 1e-5
    if not valid.any():
        return None
    n = n[valid] / norm[valid, None]
    b = np.sum(triples[valid, 0] * n, axis=1)
    err = np.abs(sample @ n.T - b)
    i = (err < 0.004).sum(0).argmax()
    keep = err[:, i] < 0.004
    if keep.mean() < 0.40:
        return None
    support = sample[keep]
    center = support.mean(0)
    _, _, vh = np.linalg.svd(support - center, full_matrices=False)
    normal = vh[-1]
    offset = normal @ center
    y, x = np.nonzero(mask)
    rays = points(x, y, np.ones(len(x)), k)
    dot = rays @ normal
    if min(abs(dot)) < 0.08:
        return None
    plane = offset / dot
    if np.any(plane <= 0):
        return None
    raw = depth[y, x] * 0.001
    good = raw > 0
    if good.sum() < 18:
        return None
    within = good & (abs(raw - plane) < 0.010)
    # Measure support over the length of the foreground and independently in each image quadrant.
    pixels = np.column_stack((x, y))
    axis = np.linalg.svd(pixels - pixels.mean(0), full_matrices=False)[2][0]
    pos = pixels @ axis
    cut = np.percentile(pos, [25, 50, 75])
    zones = np.digitize(pos, cut)
    coverage = [
        float(within[zones == j].sum() / max(1, good[zones == j].sum()))
        for j in range(4)
    ]
    return dict(
        ring_fraction=float(keep.mean()),
        measured_target_fraction=float(good.mean()),
        range_agreement=float(within.sum() / good.sum()),
        quartile_agreement=coverage,
    ), (x, y, raw, plane)


def run(data):
    rows = []
    for clip in json.loads((data / "plan.json").read_bytes()):
        camera = clip["camera"]
        session = clip["session"]
        with (
            ZipFile(data / "inputs" / clip["filename"]) as z,
            tarfile.open(data / "data" / clip["subject"] / (session + ".tar")) as tar,
        ):

            def im(kind):
                return cv2.imdecode(
                    np.frombuffer(z.read(f"{kind}/000000.png"), np.uint8), -1
                )

            seg, depth = im("seg"), im("depth")
            k = np.array(json.loads(z.read("camera.json"))["intrinsics"])
            meta = yaml.safe_load(tar.extractfile("meta.yml"))
            label = np.load(
                io.BytesIO(tar.extractfile(camera + "/labels_000000.npz").read())
            )["pose_y"]
            for target in clip["objects"]:
                row = dict(camera=camera, session=session, target=target)
                rows.append(row)
                res = measured_plane(seg == target, depth, k)
                if res is None:
                    continue
                row["sensor"], (x, y, raw, plane) = res
                # Ground truth is used only to evaluate the sensor-only proposal above.
                # Every registered object is evaluated against its original reference.
                reference = label[meta["ycb_ids"].index(target)]
                if not reference.any():
                    continue
                mesh = np.loadtxt(data / "models" / MODELS[target - 1] / "points.xyz")
                vertices = mesh @ reference[:, :3].T + reference[:, 3]
                uv = vertices @ k.T
                uv = uv[:, :2] / uv[:, 2:]
                # Use the frontmost sampled model depth within one pixel of each target ray.
                neighbors = cKDTree(uv).query_ball_point(np.column_stack((x, y)), 1.0)
                ids = np.array([i for i, v in enumerate(neighbors) if v])
                gt = np.array([vertices[neighbors[i], 2].min() for i in ids])
                ok = raw[ids] > 0
                if np.any(ok):
                    row["original_model_check"] = dict(
                        checked=int(ok.sum()),
                        raw_p50_mm=float(np.median(abs(raw[ids][ok] - gt[ok])) * 1000),
                        raw_within10mm=int((abs(raw[ids][ok] - gt[ok]) < 0.010).sum()),
                        raw_signed_p10_p50_p90_mm=(
                            1000 * np.percentile(raw[ids][ok] - gt[ok], [10, 50, 90])
                        ).tolist(),
                        plane_p50_mm=float(
                            np.median(abs(plane[ids][ok] - gt[ok])) * 1000
                        ),
                        plane_p90_mm=float(
                            np.percentile(abs(plane[ids][ok] - gt[ok]), 90) * 1000
                        ),
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_data", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    result = run(a.development_data)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
