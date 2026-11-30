"""Verify camera-relative motion from a small, spatially resolved RGB-D surface."""

import itertools

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ._multiview_registration import lift


def observed_boundary(frame, x, y, depth):
    """Require visible material in front of a distinct measured exterior."""
    mask = frame.mask > 0
    height, width = mask.shape
    colors = frame.color_rgb[y, x].astype(np.int16)
    supported = np.zeros(len(x), dtype=bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        for radius in (1, 2, 3):
            u, v = x + radius * dx, y + radius * dy
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            u, v = u.clip(0, width - 1), v.clip(0, height - 1)
            exterior = inside & ~mask[v, u]
            farther = frame.depth_mm[v, u] * 0.001 - depth > 0.02
            distinct = np.abs(colors - frame.color_rgb[v, u]).max(axis=1) > 18
            supported |= exterior & farther & distinct
    return len(np.unique(np.column_stack((x[supported], y[supported])) // 2, axis=0))


class MeasuredPatch:
    def __init__(self, frame):
        self.ready = False
        mask = np.asarray(frame.mask > 0)
        y, x = np.nonzero(mask & (frame.depth_mm > 0))
        if len(x) < 24:
            return
        depth = frame.depth_mm[y, x].astype(float) * 0.001
        median = np.median(depth)
        spread = np.clip(3 * np.median(np.abs(depth - median)), 0.012, 0.04)
        layer = np.abs(depth - median) <= spread
        if layer.sum() < max(24, 0.60 * mask.sum()):
            return
        x, y, depth = x[layer], y[layer], depth[layer]
        extent = np.column_stack((x, y))
        if np.linalg.eigvalsh(np.cov(extent.T))[0] < 1.0:
            return
        # The alternating cells expose a proposed motion to independent rays.
        cells = extent // 2
        held = (cells[:, 0] + cells[:, 1]) % 2 == 0
        if min(len(np.unique(cells[side], axis=0)) for side in (held, ~held)) < 4:
            return
        rgb = frame.color_rgb[y, x].astype(float)
        boundary_cells = observed_boundary(frame, x, y, depth)
        if np.max(rgb.std(axis=0)) < 3 or boundary_cells < 4:
            return
        import cupy as cp

        # The crop defines storage only. Outside-target and absent ranges supply
        # no material correspondence, including rays that leave the camera view.
        left, top = extent.min(axis=0)
        width, height = np.ptp(extent, axis=0) + 1
        crop = np.s_[top : top + height, left : left + width]
        self.mask = cp.asarray(mask[crop])
        self.depth = cp.asarray(frame.depth_mm[crop].astype(np.float32) * 0.001)
        self.color = cp.asarray(frame.color_rgb[crop].astype(np.float32))
        self.k = frame.intrinsics.copy()
        self.k[0, 2] -= left
        self.k[1, 2] -= top
        points = lift(extent, depth, frame.intrinsics)
        self.center = np.median(points, axis=0)
        self.axes = np.linalg.eigh(np.cov(points.T))[1].T
        self.samples = []
        for side in (~held, held):
            selected = np.flatnonzero(side)
            selected = selected[
                np.linspace(0, len(selected) - 1, min(256, len(selected)), dtype=int)
            ]
            self.samples.append(
                (
                    cp.asarray(points[selected], dtype=cp.float32),
                    cp.asarray(rgb[selected], dtype=cp.float32),
                )
            )
        self.measurements = dict(
            measured_layer_pixels=len(x), foreground_boundary_cells=boundary_cells
        )
        self.evidence = frame.evidence_hash
        self.ready = True


def agreements(source, target, poses, held):
    import cupy as cp

    points, colors = source.samples[held]
    p = cp.asarray(poses, dtype=cp.float32)
    xyz = points @ p[:, :3, :3].transpose(0, 2, 1) + p[:, None, :3, 3]
    h, w = target.mask.shape
    z = xyz[:, :, 2]
    x = cp.rint(
        target.k[0, 0] * xyz[:, :, 0] / cp.maximum(z, 0.01) + target.k[0, 2]
    ).astype(cp.int32)
    y = cp.rint(
        target.k[1, 1] * xyz[:, :, 1] / cp.maximum(z, 0.01) + target.k[1, 2]
    ).astype(cp.int32)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    measured = target.depth[y, x]
    observed = inside & target.mask[y, x] & (measured > 0)
    difference = cp.abs(measured - z)
    appearance = cp.max(cp.abs(colors - target.color[y, x]), axis=2)
    # Joint color and range evidence is continuous inside the sensor noise band.
    support = (
        observed
        * cp.maximum(0, 1 - difference / 0.015)
        * cp.maximum(0, 1 - appearance / 30.0)
    )
    return cp.asnumpy(support.mean(axis=1))


def challenge_axes(local_axes):
    axes = np.array(
        [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)], dtype=float
    )
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    axes = np.vstack((axes, local_axes, -local_axes))
    return Rotation.from_rotvec(
        np.concatenate([axes * np.deg2rad(a) for a in (45, 90, 180)])
    ).as_matrix()


def verify_patch(source, target, motion):
    """Challenge rotation and translation around the observed patch in both directions."""
    if not source.ready or not target.ready:
        return None
    turns = challenge_axes(source.axes @ motion[:3, :3].T)
    matrices = np.repeat(motion[None], len(turns) + 7, axis=0)
    matrices[1 : 1 + len(turns), :3, :3] = turns @ motion[:3, :3]
    pivot = (motion @ np.r_[source.center, 1.0])[:3]
    matrices[1 : 1 + len(turns), :3, 3] = (
        pivot - matrices[1 : 1 + len(turns), :3, :3] @ source.center
    )
    matrices[-6:, :3, 3] += np.vstack((np.eye(3), -np.eye(3))) * 0.015

    def scores(batch, held):
        return np.minimum(
            agreements(source, target, batch, held),
            agreements(target, source, np.linalg.inv(batch), held),
        )

    initial = scores(matrices, 0)
    rival_ids = np.argsort(initial[1 : 1 + len(turns)])[-4:] + 1
    neighbors = np.repeat(matrices[rival_ids], 6, axis=0)
    pixel_width = target.center[2] / target.k[0, 0]
    offsets = np.vstack((np.eye(3), -np.eye(3))) * pixel_width
    neighbors[:, :3, 3] += np.tile(offsets, (len(rival_ids), 1))
    held_scores = scores(np.concatenate((matrices, neighbors)), 1)
    fit_scores = np.concatenate((initial, scores(neighbors, 0)))
    checks = []
    for shared in (fit_scores, held_scores):
        checks.append((float(shared[0]), float(shared[1:].max())))
    if any(score < 0.55 or score - alternative < 0.08 for score, alternative in checks):
        return None
    return dict(
        method="compact_measured_patch_verified_camera_motion",
        source_hash=source.evidence,
        target_hash=target.evidence,
        fit_agreement=checks[0][0],
        fit_alternative=checks[0][1],
        held_agreement=checks[1][0],
        held_alternative=checks[1][1],
        challenged_motions=len(matrices) - 1 + len(neighbors),
        target_measurements=target.measurements,
    )


class BackgroundPoints:
    """Independent camera motion from depth-backed corner tracks outside the target."""

    def __init__(self, scene):
        self.scene = scene
        keep = np.uint8(
            (scene.first_depth > 0)
            & (cv2.dilate(scene.first_mask, np.ones((9, 9), np.uint8)) == 0)
        )
        self.uv = cv2.goodFeaturesToTrack(scene.first_gray, 384, 0.01, 8, mask=keep)

    def estimate(self, frame):
        if self.uv is None or len(self.uv) < 24:
            return None
        gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        now, fw, _ = cv2.calcOpticalFlowPyrLK(
            self.scene.first_gray, gray, self.uv, None
        )
        back, rv, _ = cv2.calcOpticalFlowPyrLK(gray, self.scene.first_gray, now, None)
        dst, src = now[:, 0], self.uv[:, 0]
        x, y = np.rint(dst).astype(int).T
        h, w = gray.shape
        good = (
            fw[:, 0].astype(bool)
            & rv[:, 0].astype(bool)
            & (np.linalg.norm(back[:, 0] - src, axis=1) < 0.7)
        )
        good &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        good &= ~(frame.mask[y, x] > 0) & (frame.depth_mm[y, x] > 0)
        src, dst, x, y = src[good], dst[good], x[good], y[good]
        cells = (src // 32).astype(int)
        held = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
        if min(len(np.unique(cells[s], axis=0)) for s in (held, ~held)) < 8:
            return None
        ix, iy = np.rint(src).astype(int).T
        xyz = lift(src, self.scene.first_depth[iy, ix] * 0.001, frame.intrinsics)
        ok, r, t, indices = cv2.solvePnPRansac(
            xyz[~held],
            dst[~held],
            frame.intrinsics,
            None,
            iterationsCount=120,
            reprojectionError=1.5,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or indices is None or len(indices) < 15:
            return None
        selected = np.flatnonzero(~held)[indices[:, 0]]
        r, t = cv2.solvePnPRefineLM(
            xyz[selected], dst[selected], frame.intrinsics, None, r, t
        )
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
        pred = xyz[held] @ pose[:3, :3].T + pose[:3, 3]
        pixels = pred @ frame.intrinsics.T
        supported = (
            np.linalg.norm(pixels[:, :2] / pixels[:, 2, None] - dst[held], axis=1) < 1.5
        )
        supported &= abs(pred[:, 2] - frame.depth_mm[y[held], x[held]] * 0.001) < 0.015
        if (
            supported.mean() < 0.65
            or len(np.unique(cells[held][supported], axis=0)) < 8
        ):
            return None
        return pose, dict(
            camera_method="depth_verified_background_corner_tracks",
            background_fit_points=len(selected),
            background_validation_points=int(supported.sum()),
        )


class MeasuredPatchGauge:
    def __init__(self, reference, scene):
        self.reference = reference
        self.scene = scene
        self.background_points = BackgroundPoints(scene)

    def link(self, frame):
        current = MeasuredPatch(frame)
        if not current.ready:
            return None
        # A background estimate supplies one motion hypothesis. Only the target
        # measurements can distinguish it from rotations or shifts of the object.
        estimate = self.background_points.estimate(frame)
        if estimate is None:
            background = self.scene.estimate_background(frame)
            if background is None:
                return None
            estimate = (
                np.linalg.inv(background[0]),
                dict(camera_method="background_descriptor_matches", **background[-1]),
            )
        motion, background_checks = estimate
        check = verify_patch(self.reference, current, motion)
        return (motion, dict(check, **background_checks)) if check is not None else None
