"""Estimate current-to-first target motion using observed contour and ranked reflectance."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def normalized(gray, mask):
    vals = gray[mask]
    if len(vals) == 0:
        return np.zeros(gray.shape, np.float32)
    bounds = np.percentile(vals, [5, 95])
    return np.clip(
        (gray.astype(np.float32) - bounds[0]) / max(bounds[1] - bounds[0], 12.0), 0, 1
    ).astype(np.float32)


def field(a, uv):
    return cv2.remap(
        a,
        uv[:, 0].astype(np.float32),
        uv[:, 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).ravel()


def jacobian(xyz, center, k):
    x, y, z = xyz.T
    du = np.column_stack(
        (
            k[0, 0] / z,
            np.full(len(z), k[0, 1]) / z,
            -(k[0, 0] * x + k[0, 1] * y) / (z * z),
        )
    )
    dv = np.column_stack((np.zeros(len(z)), k[1, 1] / z, -k[1, 1] * y / (z * z)))
    return np.column_stack((np.cross(xyz - center, du), du)), np.column_stack(
        (np.cross(xyz - center, dv), dv)
    )


def samples(first, current):
    mask = current.mask.astype(np.uint8)
    edges = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    depth = current.depth_mm.copy()
    # Choose the closest measured interior ray within two pixels of a contour.
    # A contour without adjacent measured range does not constrain translation.
    near = np.where((mask > 0) & (depth > 0), depth, 65535).astype(np.uint16)
    n = cv2.erode(near, np.ones((5, 5), np.uint8))
    measured = depth > 0
    depth = np.where(measured, depth, np.where((edges > 0) & (n < 65535), n, 0))
    rgb = cv2.cvtColor(current.color_rgb, cv2.COLOR_RGB2GRAY)
    src = cv2.cvtColor(first.color_rgb, cv2.COLOR_RGB2GRAY)
    previous = first.mask.astype(np.uint8)
    if not mask.any() or not previous.any():
        return None
    # Separate actual contours from interior texture by several pixels.
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    texture = cv2.cornerMinEigenVal(normalized(rgb, current.mask), 5)
    interior = inner & measured & (texture > 0.0001)
    indices = []
    for edge, where, s in ((True, (edges > 0) & (depth > 0), 3), (False, interior, 4)):
        y, x = np.nonzero(where)
        if len(x):
            cells = (y // s) * ((mask.shape[1] + s - 1) // s) + x // s
            order = np.lexsort((-texture[y, x], cells))
            _, selected = np.unique(cells[order], return_index=True)
            ix = order[selected]
            if len(ix) > 400:
                ix = ix[np.linspace(0, len(ix) - 1, 400, dtype=int)]
            indices.extend(zip(x[ix], y[ix], [edge] * len(ix)))
    if len(indices) < 18:
        return None
    x, y, edge = np.asarray(indices, dtype=int).T
    edge = edge.astype(bool)
    k = current.intrinsics.astype(float)
    xyz = (
        (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T)
        * depth[y, x, None]
        * 0.001
    )
    boundary = previous - cv2.erode(previous, np.ones((3, 3), np.uint8))
    sdf = cv2.distanceTransform(1 - boundary, cv2.DIST_L2, 5)
    sdf[previous > 0] *= -1
    src_gray = normalized(src, first.mask)
    dst_gray = normalized(rgb, current.mask)[y, x]
    fold = ((x // 6) + (y // 6)) % 2 == 0
    return xyz, edge, fold, dst_gray, sdf, src_gray, k


def solve(data, initial, held):
    xyz, edge, fold, gray, sdf, image, k = data
    fit = ~held
    if min((edge & fit).sum(), (edge & held).sum()) < 6 or fit.sum() < 15:
        return None
    # Relative rotations act about the measured target, avoiding camera-origin leverage.
    pivot = np.median(xyz, axis=0)
    src_center = initial[:3, :3] @ pivot + initial[:3, 3]
    rot = initial[:3, :3].copy()
    center = src_center.copy()
    for blur in (2.0, 1.0, 0.6):
        fields = [cv2.GaussianBlur(a, (0, 0), blur) for a in (sdf, image)]
        gradients = [
            (
                cv2.Sobel(a, -1, 1, 0, ksize=3, scale=0.125),
                cv2.Sobel(a, -1, 0, 1, ksize=3, scale=0.125),
            )
            for a in fields
        ]
        for _ in range(8):
            points = (xyz - pivot) @ rot.T + center
            if np.any(points[:, 2] <= 0.08):
                return None
            uvw = points @ k.T
            uv = uvw[:, :2] / uvw[:, 2:]
            a, b = jacobian(points, center, k)
            rows = []
            residuals = []
            for idx, which, weight in ((0, edge & fit, 1.0), (1, ~edge & fit, 10.0)):
                xy = uv[which]
                if len(xy) < 3:
                    continue
                res = field(fields[idx], xy) - (gray[which] if idx else 0)
                j = (
                    field(gradients[idx][0], xy)[:, None] * a[which]
                    + field(gradients[idx][1], xy)[:, None] * b[which]
                ) * weight
                res = res * weight
                w = np.sqrt(1 / np.maximum(1, abs(res) / 2.0))
                rows.append(j * w[:, None])
                residuals.append(res * w)
            mat = np.vstack(rows)
            rhs = np.concatenate(residuals)
            step, _, rank, _ = np.linalg.lstsq(mat, -rhs, rcond=1e-6)
            if rank < 6:
                return None
            step /= max(
                1.0, np.linalg.norm(step[:3]) / 0.12, np.linalg.norm(step[3:]) / 0.015
            )
            rot = Rotation.from_rotvec(step[:3]).as_matrix() @ rot
            center += step[3:]
            if np.linalg.norm(step[:3]) < 0.0003 and np.linalg.norm(step[3:]) < 0.00005:
                break
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = center - rot @ pivot
    points = xyz @ rot.T + out[:3, 3]
    u = points @ k.T
    uv = u[:, :2] / u[:, 2:]
    mask = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < image.shape[1] - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < image.shape[0] - 1)
    )
    if not mask[held].all():
        return None
    e = abs(field(sdf, uv[held & edge]))
    pix = held & ~edge
    photo = (
        float(np.median(abs(field(image, uv[pix]) - gray[pix])))
        if pix.sum() >= 4
        else None
    )
    return out, {
        "edge_cells": len(e),
        "edge_p80": float(np.percentile(e, 80)),
        "texture_cells": int(pix.sum()),
        "photo_median": photo,
    }


def estimate(first, current, forward):
    data = samples(first, current)
    if data is None:
        return {"stage": "few_samples"}
    fits = []
    seed = np.linalg.inv(forward)
    for held in (data[2], ~data[2]):
        fit = solve(data, seed, held)
        if fit is None:
            return {"stage": "underconstrained"}
        fits.append(fit)
    a, b = [f[0] for f in fits]
    center = np.r_[np.median(data[0], axis=0), 1.0]
    deg = float(np.rad2deg(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()))
    mm = float(1000 * np.linalg.norm(((a - b) @ center)[:3]))
    checks = [f[1] for f in fits]
    if (
        deg > 8
        or mm > 12
        or any(
            c["edge_p80"] > 2.5 or c["photo_median"] is None or c["photo_median"] > 0.12
            for c in checks
        )
    ):
        return dict(stage="disagree", fold_deg=deg, fold_mm=mm, checks=checks)
    # Average rotations on SO(3) and translations at the observed pivot.
    mean = Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])).mean().as_matrix()
    output = np.eye(4)
    output[:3, :3] = mean
    output[:3, 3] = ((a + b) @ center)[:3] * 0.5 - mean @ center[:3]
    return dict(
        stage="accepted",
        pose=np.linalg.inv(output).tolist(),
        fold_deg=deg,
        fold_mm=mm,
        checks=checks,
    )
