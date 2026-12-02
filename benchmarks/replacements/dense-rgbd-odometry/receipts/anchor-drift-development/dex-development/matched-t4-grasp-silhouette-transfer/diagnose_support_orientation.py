"""Measure whether a local support normal transfers to a later measured foreground plane."""

import argparse
import io
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def plane(mask, depth, k):
    y, x = np.nonzero(mask & (depth > 0))
    if len(x) < 48:
        return None
    ix = np.linspace(0, len(x) - 1, min(600, len(x)), dtype=int)
    z = depth[y[ix], x[ix]] * 0.001
    xyz = np.column_stack(
        ((x[ix] - k[0, 2]) * z / k[0, 0], (y[ix] - k[1, 2]) * z / k[1, 1], z)
    )
    rng = np.random.default_rng(3101)
    triples = xyz[rng.integers(len(z), size=(144, 3))]
    n = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-5
    if not ok.any():
        return None
    n = n[ok] / norm[ok, None]
    b = (n * triples[ok, 0]).sum(1)
    inside = np.abs(xyz @ n.T - b) < 0.004
    best = inside[:, inside.sum(0).argmax()]
    if best.mean() < 0.4:
        return None
    chosen = xyz[best]
    center = chosen.mean(0)
    _, s, vh = np.linalg.svd(chosen - center, full_matrices=False)
    if s[1] / np.sqrt(len(chosen)) < 0.005:
        return None
    return vh[-1], float(best.mean()), center


def silhouette_frame(mask, intrinsics, surface):
    y, x = np.nonzero(mask)
    if len(x) < 24:
        return None
    rays = np.column_stack(
        (
            (x - intrinsics[0, 2]) / intrinsics[0, 0],
            (y - intrinsics[1, 2]) / intrinsics[1, 1],
            np.ones(len(x)),
        )
    )
    normal, _, center = surface
    d = rays @ normal
    if min(abs(d)) < 0.08:
        return None
    ranges = (center @ normal) / d
    if np.min(ranges) <= 0:
        return None
    points = rays * ranges[:, None]
    _, s, vh = np.linalg.svd(points - points.mean(0), full_matrices=False)
    if s[1] < 1e-6:
        return None
    along = vh[0]
    cross = np.cross(normal, along)
    return np.column_stack((along, cross, normal)), float(s[0] / s[1])


def evaluate(data):
    records = []
    for clip in json.loads((data / "plan.json").read_bytes()):
        camera = clip["camera"]
        session = clip["session"]
        with (
            ZipFile(data / "inputs" / clip["filename"]) as z,
            tarfile.open(data / "data" / clip["subject"] / (session + ".tar")) as t,
        ):

            def image(k, i):
                return cv2.imdecode(
                    np.frombuffer(z.read(f"{k}/{i:06d}.png"), np.uint8), -1
                )

            k = np.array(json.loads(z.read("camera.json"))["intrinsics"])
            meta = yaml.safe_load(t.extractfile("meta.yml"))
            anchors = {}
            rows = {}
            for i in range(0, clip["frames"], 4):
                seg, depth = image("seg", i), image("depth", i)
                with np.load(
                    io.BytesIO(t.extractfile(f"{camera}/labels_{i:06d}.npz").read())
                ) as f:
                    refs = f["pose_y"]
                for target in clip["objects"]:
                    m = np.uint8(seg == target)
                    if i == 0:
                        row = dict(
                            session=session,
                            camera=camera,
                            target=target,
                            observations=[],
                        )
                        rows[target] = row
                        records.append(row)
                        ring = (cv2.dilate(m, np.ones((27, 27), np.uint8)) > 0) & (
                            cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0
                        )
                        source = plane(ring, depth, k)
                        ref = refs[meta["ycb_ids"].index(target)]
                        if source is not None and ref.any():
                            anchors[target] = (
                                source[0],
                                Rotation.from_matrix(ref[:, :3]).as_matrix(),
                                silhouette_frame(m, k, source),
                            )
                        continue
                    if target not in anchors:
                        continue
                    current = plane(
                        cv2.erode(m, np.ones((3, 3), np.uint8)) > 0, depth, k
                    )
                    ref = refs[meta["ycb_ids"].index(target)]
                    if current is None or not ref.any():
                        continue
                    first, rotation, prior = anchors[target]
                    true_motion = (
                        Rotation.from_matrix(ref[:, :3]).as_matrix() @ rotation.T
                    )
                    expected = true_motion @ first
                    angle = np.degrees(
                        np.arccos(np.clip(abs(current[0] @ expected), 0, 1))
                    )
                    obs = dict(
                        index=i,
                        normal_discrepancy_deg=float(angle),
                        foreground_plane_fraction=current[1],
                    )
                    basis = silhouette_frame(m, k, current)
                    if prior is not None and basis is not None:
                        obs["source_axis_ratio"] = prior[1]
                        obs["current_axis_ratio"] = basis[1]
                        errors = []
                        for u, v in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                            motion = (basis[0] * np.array([u, v, u * v])) @ prior[0].T
                            errors.append(
                                float(
                                    np.rad2deg(
                                        Rotation.from_matrix(
                                            motion.T @ true_motion
                                        ).magnitude()
                                    )
                                )
                            )
                        obs["orientation_discrepancies_deg"] = errors
                    rows[target]["observations"].append(obs)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(evaluate(a.data), indent=2) + "\n")
