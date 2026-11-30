"""Recover a relative pose from the mutually visible part of two measured target surfaces."""
import cv2
import numpy as np

from ._multiview_registration import lift, transform
from ._scene_motion_link import image_points


class MeasuredPatch:
    def __init__(self, frame):
        mask = np.uint8(frame.mask > 0)
        x, y, w, h = cv2.boundingRect(mask)
        self.xyz = None
        if min(w, h) < 4:
            return
        left, top = max(0, x-3), max(0, y-3)
        crop = np.s_[top:y+h+3, left:x+w+3]
        self.k = frame.intrinsics.copy()
        self.k[:2, 2] -= [left, top]
        self.mask = mask[crop]
        self.depth = frame.depth_mm[crop].astype(np.float32) * .001
        self.rgb = cv2.GaussianBlur(frame.color_rgb[crop].astype(np.float32), (3, 3), .8)
        gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.gray = gray
        self.dx = cv2.Sobel(gray, -1, 1, 0, ksize=3, scale=.125)
        self.dy = cv2.Sobel(gray, -1, 0, 1, ksize=3, scale=.125)
        valid = (cv2.erode(self.mask, np.ones((3, 3), np.uint8)) > 0) & (self.depth > 0)
        py, px = np.nonzero(valid)
        if len(px) < 32:
            return
        # One independent measurement per image cell. Select before viewing
        # the destination image, including for the validation cells.
        cell = np.column_stack(((px+left)//4, (py+top)//4))
        strength = np.hypot(self.dx[py, px], self.dy[py, px])
        order = np.argsort(-strength, kind="stable")
        _, index = np.unique(cell[order], axis=0, return_index=True)
        selected = order[index]
        if len(selected) > 1200:
            selected = selected[np.linspace(0, len(selected)-1, 1200, dtype=int)]
        self.x, self.y = px[selected], py[selected]
        self.cells = cell[selected]
        self.xyz = lift(np.column_stack((self.x, self.y)), self.depth[self.y, self.x], self.k)
        self.held = (self.cells[:, 0] + 2*self.cells[:, 1]) % 3 == 0
        # Measured normals only, excluding depth discontinuities and missing ranges.
        yy, xx = np.indices(self.mask.shape)
        z = self.depth
        points = np.dstack(((xx-self.k[0, 2])*z/self.k[0, 0], (yy-self.k[1, 2])*z/self.k[1, 1], z))
        a = points[1:-1, 2:]-points[1:-1, :-2]
        b = points[2:, 1:-1]-points[:-2, 1:-1]
        n = np.cross(a, b)
        good = ((abs(a[:, :, 2]) < .012) & (abs(b[:, :, 2]) < .012) &
                (abs(z[1:-1, 2:]-z[1:-1, 1:-1]) < .012) & (abs(z[2:, 1:-1]-z[1:-1, 1:-1]) < .012))
        self.normals = np.zeros_like(points)
        self.normals[1:-1, 1:-1] = n * good[:, :, None] / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)


def observations(a, b, pose):
    p = transform(a.xyz, pose)
    uv = image_points(p, b.k)
    x, y = np.rint(uv).astype(int).T
    h, w = b.mask.shape
    inside = (x >= 1) & (x < w-1) & (y >= 1) & (y < h-1) & (p[:, 2] > .01)
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    z = b.depth[y, x]
    # A nearer measured surface can hide this sample. A farther surface
    # cannot explain the missing foreground and counts against the hypothesis.
    visible = inside & (z > 0) & (z >= p[:, 2]-.012)
    paired = visible & (b.mask[y, x] > 0) & (abs(z-p[:, 2]) < .012)
    idx = np.flatnonzero(paired)
    if len(idx) < 12:
        return None
    x, y, p, uv = x[idx], y[idx], p[idx], uv[idx]
    sx, sy = a.x[idx], a.y[idx]
    held = a.held[idx]
    if held.sum() < 4 or (~held).sum() < 8:
        return None
    # Use the same offset for held-out and fitted measurements. Its estimate
    # uses fitting samples alone. RGB channels retain evidence against distractors.
    rgb = b.rgb[y, x] - a.rgb[sy, sx]
    rgb -= np.median(rgb[~held], axis=0)
    d = uv - np.column_stack((x, y))
    intensity = b.gray[y, x] + d[:, 0]*b.dx[y, x] + d[:, 1]*b.dy[y, x] - a.gray[sy, sx]
    intensity -= np.median(intensity[~held])
    grad = np.zeros_like(p)
    grad[:, 0] = b.dx[y, x]*b.k[0, 0]/p[:, 2]
    grad[:, 1] = b.dy[y, x]*b.k[1, 1]/p[:, 2]
    grad[:, 2] = -(grad[:, :2]*p[:, :2]).sum(1)/p[:, 2]
    normal = b.normals[y, x]
    plane = ((p-lift(np.column_stack((x, y)), b.depth[y, x], b.k))*normal).sum(1)
    center = np.median(p, axis=0)
    jp = np.column_stack((np.cross(p-center, grad), grad))/8.
    jz = np.column_stack((np.cross(p-center, normal), normal))/.003
    fit = ~held & (abs(rgb).max(1) < 24)
    if fit.sum() < 8:
        return None
    j = np.vstack((jp[fit], jz[fit]))
    r = np.concatenate((intensity[fit]/8., plane[fit]/.003))
    return j, r, center, dict(
        held=len(idx[held]), visible_held=int((a.held & visible).sum()),
        consistent=int((held & (abs(rgb).max(1) < 20) & (abs(plane) < .006)).sum()),
        normal_cells=int((held & (np.linalg.norm(normal, axis=1) > .5)).sum()),
        median_color=float(np.median(abs(rgb[held]).max(1))),
    )


def visible_surface_link(first, current, seed):
    a, b = MeasuredPatch(first), MeasuredPatch(current)
    if a.xyz is None or b.xyz is None:
        return None
    pose = seed.copy()
    for _ in range(5):
        obs = observations(a, b, pose)
        if obs is None:
            return None
        j, residual, center, _ = obs
        weights = (1 + residual**2)**-.25
        step, _, rank, _ = np.linalg.lstsq(j*weights[:, None], -residual*weights, rcond=1e-7)
        if rank < 6 or np.linalg.norm(step[:3]) > .2 or np.linalg.norm(step[3:]) > .02:
            return None
        rotation = cv2.Rodrigues(step[:3])[0]
        pose[:3, 3] = rotation @ (pose[:3, 3]-center) + center + step[3:]
        pose[:3, :3] = rotation @ pose[:3, :3]
        if np.linalg.norm(step[:3]) < .002 and np.linalg.norm(step[3:]) < .0002:
            break
    checks = []
    for source, target, hypothesis in ((a, b, pose), (b, a, np.linalg.inv(pose))):
        obs = observations(source, target, hypothesis)
        if obs is None:
            return None
        j, _, _, check = obs
        if check["consistent"] < max(4, .65*check["visible_held"]) or check["normal_cells"] < 3:
            return None
        if np.linalg.matrix_rank(j) < 6:
            return None
        covariance = np.linalg.inv(j.T @ j)
        angle = np.rad2deg(np.sqrt(np.linalg.eigvalsh(covariance[:3, :3])[-1]))
        shift_mm = np.sqrt(np.linalg.eigvalsh(covariance[3:, 3:])[-1])*1000
        if angle > 5 or shift_mm > 3:
            return None
        checks.append(dict(check, rotation_sd_deg=float(angle), center_sd_mm=float(shift_mm)))
    return pose, dict(method="mutually_visible_measured_patches", source_hash=first.evidence_hash,
                      target_hash=current.evidence_hash, forward=checks[0], reverse=checks[1])
