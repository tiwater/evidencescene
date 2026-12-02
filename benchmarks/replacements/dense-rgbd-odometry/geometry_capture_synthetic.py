"""Procedural CPU diagnostic of textureless tracking and ambiguous geometry."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend


def render(rays, objects, rotation, translation):
    origin = -translation @ rotation
    ray = rays @ rotation
    depth = np.full(rays.shape[:2], np.inf)
    for center, radii in objects:
        a = ray / radii
        b = (origin - center) / radii
        aa = (a * a).sum(-1)
        ab = (a * b).sum(-1)
        disc = ab**2 - aa * ((b * b).sum() - 1)
        z = (-ab - np.sqrt(np.maximum(0, disc))) / aa
        depth = np.minimum(depth, np.where((disc > 0) & (z > 0), z, np.inf))
    mask = np.isfinite(depth)
    return np.rint(np.where(mask, depth, 0) * 1000).astype(np.uint16), mask


def run(seed, kind):
    rng = np.random.default_rng(seed)
    k = np.array([[210.0, 0.0, 96.0], [0.0, 210.0, 72.0], [0.0, 0.0, 1.0]])
    y, x = np.indices((144, 192))
    rays = np.stack(((x - 96) / 210, (y - 72) / 210, np.ones((144, 192))), axis=-1)
    rgb = np.full((144, 192, 3), 127, np.uint8)
    origin = np.array([0.0, 0.0, 0.65])
    centers = rng.uniform(-0.05, 0.05, (4, 3))
    radii = rng.uniform(0.025, 0.064, (4, 3))
    objects = list(zip(centers, radii))
    if kind == "sphere":
        objects = [(np.zeros(3), np.repeat(rng.uniform(0.05, 0.08), 3))]
    velocity = rng.normal(size=3)
    velocity *= 0.012 / np.linalg.norm(velocity)
    delta = rng.uniform(-0.001, 0.001, 3)
    input_digest = hashlib.sha256()
    backend = MultiviewRgbdBackend(device="cpu")
    rows = []
    reference_frame = None
    try:
        for i in range(24):
            rotation = cv2.Rodrigues(velocity * i)[0]
            translation = origin + delta * i
            z, m = render(rays, objects, rotation, translation)
            if kind == "plane":
                m = (abs(x - 96) < 26) & (abs(y - 72) < 20)
                z = np.where(m, 650, 0).astype(np.uint16)
            elif kind == "empty_depth":
                z.fill(0)
            elif kind == "holes":
                z[rng.random(z.shape) < 0.12] = 0
            for part in (rgb, z, m):
                input_digest.update(part)
            ts = 1_000_000_000 + i * 33_333_333
            frame = RegisteredBundleTrackInput(
                ("synthetic", 0, "camera", 0, "rgb", "rgbd", "target"),
                ts,
                ts,
                rgb,
                z,
                m,
                k,
                str(i),
            )
            start = time.perf_counter()
            row = backend.track_registered(frame)
            elapsed = 1000 * (time.perf_counter() - start)
            estimate = row["camera_from_object"]
            item = dict(i=i, published=estimate is not None, latency_ms=elapsed)
            if estimate is not None and reference_frame is None:
                reference_frame = i
            if (
                estimate is not None
                and reference_frame == 0
                and kind in ("solid", "holes")
            ):
                p = np.asarray(estimate)
                item["rotation_deg"] = float(
                    np.rad2deg(
                        np.arccos(
                            np.clip((np.trace(p[:3, :3].T @ rotation) - 1) / 2, -1, 1)
                        )
                    )
                )
                item["origin_mm"] = float(
                    np.linalg.norm(p[:3, :3] @ origin + p[:3, 3] - translation) * 1000
                )
            rows.append(item)
    finally:
        backend.close()
    return dict(
        kind=kind, seed=seed, input_sha256=input_digest.hexdigest(), frames=rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.write_text(
        json.dumps(
            [
                run(seed, kind)
                for seed in (11, 29, 53)
                for kind in ("solid", "holes", "sphere", "plane", "empty_depth")
            ],
            indent=2,
        )
        + "\n"
    )
