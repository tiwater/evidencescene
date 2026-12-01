"""Search translation on the GPU at a fixed independently proposed rotation."""

import cupy as cp
import cv2
import numpy as np
from ._grasp_support import target_points


def observed(frame, k):
    p = target_points(frame)
    if p is None:
        return None
    pix = p @ k.T
    x, y = np.rint(pix[:, :2] / pix[:, 2:]).astype(int).T
    held = (x // 5 + 2 * (y // 5)) % 3 == 0
    if min(held.sum(), (~held).sum()) < 6:
        return None
    return dict(
        points=cp.asarray(p, dtype=cp.float32),
        colors=cp.asarray(frame.color_rgb[y, x], dtype=cp.float32),
        hold=cp.asarray(held),
        mask=cp.asarray(frame.mask, dtype=cp.bool_),
        image=cp.asarray(frame.color_rgb),
        depth=cp.asarray(frame.depth_mm),
    )


def scores(a, b, k, rot, t, held):
    def direction(src, dst, r, offset):
        use = src["hold"] if held else ~src["hold"]
        p = src["points"][use] @ r.T
        xyz = p[None] + offset[:, None]
        z = xyz[:, :, 2]
        x = cp.rint(xyz[:, :, 0] / cp.maximum(z, 0.01) * k[0, 0] + k[0, 2]).astype(
            cp.int32
        )
        y = cp.rint(xyz[:, :, 1] / cp.maximum(z, 0.01) * k[1, 1] + k[1, 2]).astype(
            cp.int32
        )
        h, w = dst["mask"].shape
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (z > 0.01)
        x = cp.clip(x, 0, w - 1)
        y = cp.clip(y, 0, h - 1)
        on = inside & dst["mask"][y, x]
        real = dst["depth"][y, x] * 0.001
        delta = z - real
        color = cp.mean(
            (dst["image"][y, x].astype(cp.float32) - src["colors"][use][None]) ** 2,
            axis=2,
        )
        material = cp.exp(-color / (2 * 25**2)) * cp.exp(-0.5 * (delta / 0.018) ** 2)
        impossible = inside & (~on) & (real > 0) & (z < real + 0.01)
        return ((0.20 + material) * on - 0.30 * impossible).mean(axis=1)

    return direction(a, b, rot, t) + direction(b, a, rot.T, -t @ rot)


def refine(first, now, k, motion):
    a = observed(first, k)
    b = observed(now, k)
    if a is None or b is None:
        return None
    r = cp.asarray(motion[:3, :3], dtype=cp.float32)
    seed = cp.asarray(motion[:3, 3], dtype=cp.float32)
    offsets = cp.stack(
        cp.meshgrid(*[cp.arange(-2, 3, dtype=cp.float32)] * 3, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    t = seed
    for step in (0.04, 0.014, 0.005):
        proposals = t + offsets * step
        e = scores(a, b, k, r, proposals, False)
        t = proposals[int(cp.argmax(e))]
    fit = scores(a, b, k, r, cp.stack((seed, t)), False).get()
    hold = scores(a, b, k, r, cp.stack((seed, t)), True).get()
    info = {
        "fit_gain": float(fit[1] - fit[0]),
        "held_gain": float(hold[1] - hold[0]),
        "held_before": float(hold[0]),
        "held_after": float(hold[1]),
    }
    if min(info["fit_gain"], info["held_gain"]) < 0.01:
        return motion, info
    result = motion.copy()
    result[:3, 3] = t.get()
    return result, info
