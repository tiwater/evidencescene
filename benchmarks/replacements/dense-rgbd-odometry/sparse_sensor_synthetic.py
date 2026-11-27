"""Generate seed-fixed depth and rigid-motion controls for the sparse-fit experiments."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def surface():
    from evidencescene.tracking._multiview_registration import surface_depth

    y, x = np.indices((96, 128))
    mask = (x - 64) ** 2 / 55**2 + (y - 48) ** 2 / 41**2 < 1
    base = 1 / (1.54 + 0.001 * (x - 64) - 0.002 * (y - 48))
    rows = []
    for step in (0, 0.006, 0.025):
        truth = base + (x > 64) * step
        for sigma in (0, 0.001, 0.003):
            rng = np.random.default_rng(279)
            z = np.where(
                mask,
                np.rint((truth + rng.normal(0, sigma, truth.shape)) * 1000) / 1000,
                0,
            )
            z[rng.random(z.shape) < 0.08] = 0
            yy, xx = np.nonzero(mask & (z > 0))
            raw = z[yy, xx]
            smoothed = surface_depth(z, mask, xx, yy)
            for name, m in [("all", xx >= 0), ("step_boundary", abs(xx - 64.5) < 1)]:
                errors = [(v - truth[yy, xx])[m] * 1000 for v in (raw, smoothed)]
                rows.append(
                    dict(
                        step_mm=step * 1000,
                        noise_sd_mm=sigma * 1000,
                        region=name,
                        n=int(m.sum()),
                        rmse_mm=[float(np.mean(e**2) ** 0.5) for e in errors],
                        p95_abs_mm=[float(np.percentile(abs(e), 95)) for e in errors],
                    )
                )
    return rows


def pose():
    from evidencescene.tracking._multiview_registration import (
        rigid,
        lift,
        transform,
        refine_bearings,
    )

    rows = []
    for radius in (0.04, 0.10):
        for focal in (280.0, 800.0):
            for axial in (0.001, 0.003, 0.008):
                data = []
                for seed in range(80):
                    rng = np.random.default_rng(seed)
                    k = np.array([[focal, 0, 128.0], [0, focal, 96.0], [0, 0, 1]])
                    src0 = rng.uniform(-radius, radius, (40, 3))
                    src0[:, 2] *= 0.3
                    src0[:, 2] += 0.65
                    rot = cv2.Rodrigues(rng.normal(0, 0.07, 3))[0]
                    center = src0.mean(0)
                    t = center - rot @ center + rng.normal(0, 0.003, 3)
                    dst0 = src0 @ rot.T + t

                    def measure(pts):
                        uv = (
                            pts[:, :2] / pts[:, 2:] * focal
                            + k[:2, 2]
                            + rng.normal(0, 0.6, (len(pts), 2))
                        )
                        z = pts[:, 2] + rng.normal(0, axial, len(pts))
                        return uv, z, lift(uv, z, k)

                    _, _, src = measure(src0)
                    uv, z, dst = measure(dst0)
                    raw = rigid(src, dst)
                    refined = refine_bearings(src, uv, z, k, raw)

                    def loss(p):
                        return (
                            np.mean(np.linalg.norm(transform(src0, p) - dst0, axis=1))
                            * 1000
                        )

                    data.append([loss(raw), loss(refined)])
                rows.append(
                    dict(
                        radius=radius,
                        focal=focal,
                        axial_sd_mm=axial * 1000,
                        trials=len(data),
                        mean_landmark_error_mm=np.mean(data, axis=0).tolist(),
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=("surface", "pose"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = surface() if args.test == "surface" else pose()
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
