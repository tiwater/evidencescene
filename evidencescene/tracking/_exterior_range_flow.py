"""Metric camera links from measured exterior points and GPU forward-backward image flow."""

import cv2
import numpy as np
import torch

from ._multiview_registration import lift, transform


class MeasuredExterior:
    def __init__(self, frame):
        self.k = frame.intrinsics
        self.gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        self.depth = frame.depth_mm
        mask = np.asarray(frame.mask > 0, np.uint8)
        self.exterior = cv2.dilate(mask, np.ones((9, 9), np.uint8)) == 0
        score = cv2.cornerMinEigenVal(self.gray, 5)
        valid = self.exterior & (self.depth > 0) & (score > 1e-5)
        y, x = np.nonzero(valid)
        cells = (y // 16) * ((mask.shape[1] + 15) // 16) + x // 16
        rank = np.lexsort((-score[y, x], cells))
        first = np.unique(cells[rank], return_index=True)[1]
        take = rank[first]
        self.pixels = np.column_stack((x[take], y[take])).astype(np.float32)
        self.xyz = lift(self.pixels, self.depth[y[take], x[take]] * 0.001, self.k)
        h, w = mask.shape
        grid = tuple(max(8, round(v * 384 / max(w, h) / 8) * 8) for v in (w, h))
        self.scale = np.array(grid, dtype=np.float32) / [w, h]
        self.image = cv2.resize(frame.color_rgb, grid, interpolation=cv2.INTER_AREA)


def _dense_pair(left, right, model):
    rgb = (
        torch.from_numpy(np.stack((left.image, right.image)))
        .to("cuda")
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 127.5
        - 1
    )
    with torch.inference_mode():
        return (
            model(rgb, rgb.flip(0), num_flow_updates=12)[-1]
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )


def _sample(field, uv):
    # cv2.remap supports at most 32767 rows, and the grid here has at most one point per exterior cell.
    mapping = uv.astype(np.float32)
    return cv2.remap(field, mapping[:, 0:1], mapping[:, 1:2], cv2.INTER_LINEAR)[:, 0]


def _fit(source, destination, forward, backward):
    p = source.pixels
    if len(p) < 24:
        return None
    scaled = (p + 0.5) * source.scale - 0.5
    next_scaled = scaled + _sample(forward, scaled)
    closure = next_scaled + _sample(backward, next_scaled) - scaled
    guess = ((next_scaled + 0.5) / destination.scale - 0.5).astype(np.float32)
    opts = dict(winSize=(15, 15), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(
        source.gray, destination.gray, p, guess.copy(), **opts
    )
    back, rev, _ = cv2.calcOpticalFlowPyrLK(
        destination.gray, source.gray, q, p.copy(), **opts
    )
    consistent = ((ok.ravel() > 0) & (rev.ravel() > 0)
                  & (np.linalg.norm(closure, axis=1) < 1.25)
                  & (np.linalg.norm(back - p, axis=1) < 1.2)
                  & (np.linalg.norm(q - guess, axis=1) < 4))
    return _fit_metric(p, source.xyz, destination, q, consistent)


def _fit_metric(p, xyz_source, destination, q, consistent):
    x, y = np.rint(q).astype(int).T
    h, w = destination.gray.shape
    take = consistent & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    take &= destination.exterior[y, x]
    cells = np.floor(p[take] / 32).astype(int)
    held = (cells[:, 0] + 2 * cells[:, 1]) % 4 == 0
    obj, uv = xyz_source[take], q[take]
    if (~held).sum() < 15 or len(np.unique(cells[held], axis=0)) < 5:
        return None
    ok, r, t, inliers = cv2.solvePnPRansac(
        obj[~held],
        uv[~held],
        destination.k,
        None,
        iterationsCount=160,
        reprojectionError=2.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 12:
        return None
    indices = np.flatnonzero(~held)[inliers.ravel()]
    r, t = cv2.solvePnPRefineLM(obj[indices], uv[indices], destination.k, None, r, t)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    xyz = transform(obj[held], matrix)
    proj = xyz @ destination.k.T
    residual = np.linalg.norm(
        proj[:, :2] / np.maximum(proj[:, 2:], 0.01) - uv[held], axis=1
    )
    valid = (xyz[:, 2] > 0) & (residual < 2)
    if valid.mean() < 0.7 or len(np.unique(cells[held][valid], axis=0)) < 5:
        return None
    observed = destination.depth[y[take][held], x[take][held]] * 0.001
    known = valid & (observed > 0)
    if known.sum() >= 6 and np.median(abs(xyz[known, 2] - observed[known])) > 0.015:
        return None
    return matrix, dict(
        fit_inliers=len(indices),
        background_validation_inliers=int(valid.sum()),
        validation_regions=len(np.unique(cells[held][valid], axis=0)),
        measured_validation_ranges=int(known.sum()),
        median_validation_px=float(np.median(residual)),
    )


def exterior_motion(earlier, current, get_model):
    if (
        max(len(earlier.pixels), len(current.pixels)) < 24
        or min(earlier.image.shape[:2]) < 128
    ):
        return None
    forward, backward = _dense_pair(earlier, current, get_model())
    estimates = []
    a = _fit(earlier, current, forward, backward)
    if a is not None:
        estimates.append((a[0], dict(a[1], direction="forward")))
    b = _fit(current, earlier, backward, forward)
    if b is not None:
        estimates.append((np.linalg.inv(b[0]), dict(b[1], direction="reverse")))
    if not estimates:
        return None
    from ._context_rgbd_flow import WEIGHTS_SHA256

    motion, checks = max(
        estimates, key=lambda entry: entry[1]["background_validation_inliers"]
    )
    return motion, dict(
        checks, method="measured_exterior_flow", flow_weights_sha256=WEIGHTS_SHA256
    )


def _sparse_fit(source, destination):
    if len(source.pixels) < 24:
        return None
    ids = np.linspace(0, len(source.pixels)-1, min(192, len(source.pixels)), dtype=int)
    p = source.pixels[ids]
    options = dict(winSize=(15,15), maxLevel=3)
    q, forward, _ = cv2.calcOpticalFlowPyrLK(source.gray, destination.gray, p, None, **options)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(destination.gray, source.gray, q, None, **options)
    consistent = ((forward.ravel()>0) & (reverse.ravel()>0) & (np.linalg.norm(back-p,axis=1)<1.2))
    return _fit_metric(p,source.xyz[ids],destination,q,consistent)


def reciprocal_sparse_motion(source, destination):
    forward = _sparse_fit(source, destination)
    if forward is None or forward[1]["measured_validation_ranges"] < 6:
        return None
    backward = _sparse_fit(destination, source)
    if backward is None or backward[1]["measured_validation_ranges"] < 6:
        return None
    closure = backward[0] @ forward[0]
    angle = np.degrees(np.arccos(np.clip((np.trace(closure[:3,:3])-1)*.5,-1,1)))
    shift = np.percentile(np.linalg.norm(transform(source.xyz,closure)-source.xyz,axis=1),90)
    if angle > 2 or shift > .01:
        return None
    estimates = [(forward[0], forward[1]), (np.linalg.inv(backward[0]), backward[1])]
    pose, evidence = max(estimates, key=lambda v:v[1]["background_validation_inliers"])
    return pose, dict(evidence, method="reciprocal_sparse_exterior",
                      forward_fit=forward[1], reverse_fit=backward[1],
                      closure_angle_deg=float(angle), closure_p90_m=float(shift))
