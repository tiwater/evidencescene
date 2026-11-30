"""Calibrate image-derived target ranges using multiple local measured background regions."""

import cv2
import numpy as np


def local_ranges(frame, direct, reflected):
    measured = frame.depth_mm
    mask = np.asarray(frame.mask > 0)
    x, y, width, height = cv2.boundingRect(np.uint8(mask))
    if min(width, height) < 4:
        return None
    margin = max(width, height, 24)
    crop = np.s_[
        max(0, y - margin) : y + height + margin,
        max(0, x - margin) : x + width + margin,
    ]
    usable = np.zeros(mask.shape, bool)
    usable[crop] = True
    usable &= ~mask & (measured > 0) & np.isfinite(direct) & np.isfinite(reflected)
    usable &= (direct > 0.08) & (reflected > 0.08)
    v, u = np.nonzero(usable)
    if len(u) < 64:
        return None
    block = max(6, margin // 3)
    coords = np.column_stack((v // block, u // block))
    cells, labels = np.unique(coords, axis=0, return_inverse=True)
    ratios = np.log(
        measured[v, u, None] * 0.001 / np.column_stack((direct[v, u], reflected[v, u]))
    )
    medians = []
    locations = []
    for i, cell in enumerate(cells):
        values = ratios[labels == i]
        if len(values) < 9:
            continue
        med = np.median(values, axis=0)
        if np.max(np.median(abs(values - med), axis=0)) > 0.08:
            continue
        medians.append(med)
        locations.append(cell)
    if len(locations) < 6:
        return None
    samples, locations = np.asarray(medians), np.asarray(locations)
    held = (locations[:, 0] + 2 * locations[:, 1]) % 3 == 0
    if held.sum() < 2 or (~held).sum() < 4:
        return None
    scale = np.median(samples[~held], axis=0)
    error = np.max(abs(samples - scale), axis=1)
    if np.median(error[~held]) > 0.08 or np.quantile(error[held], 0.75) > 0.10:
        return None
    if np.any(abs(scale) > np.log(4)):
        return None
    za, zb = direct * np.exp(scale[0]), reflected * np.exp(scale[1])
    if not (np.isfinite(za[mask]).all() and np.isfinite(zb[mask]).all()):
        return None
    interval = np.column_stack((za[mask], zb[mask]))
    if interval.min() < 0.08 or interval.max() > 8:
        return None
    disagreement = np.quantile(abs(np.log(za[mask] / zb[mask])), 0.9)
    if disagreement > 0.16:
        return None
    result = measured.copy()
    fill = mask & (measured == 0)
    result[fill] = np.rint(1000 * np.sqrt(za[fill] * zb[fill])).astype(measured.dtype)
    info = dict(
        source="metric_prior_calibrated_by_local_background",
        source_hash=frame.evidence_hash,
        fit_cells=int((~held).sum()),
        validation_cells=int(held.sum()),
        direct_scale=float(np.exp(scale[0])),
        reflected_scale=float(np.exp(scale[1])),
        validation_p75_abs_log_error=float(np.quantile(error[held], 0.75)),
        target_p90_abs_log_disagreement=float(disagreement),
        requires_measured_pose_link=True,
        missing_pixels_filled=int(fill.sum()),
        measured_foreground_pixels=int(np.count_nonzero(mask & (measured > 0))),
    )
    return result, info


class BoundedBearingRegistration:
    """Check image correspondences against alternate plausible source depth surfaces."""

    def __init__(self, frame, modeled_depth, calibration):
        self.ready = False
        self.source = frame.evidence_hash
        self.intrinsics = frame.intrinsics.copy()
        self.gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        self.mask = np.uint8(frame.mask > 0)
        interior = cv2.erode(self.mask, np.ones((3, 3), np.uint8))
        strength = cv2.cornerMinEigenVal(self.gray, 3)
        y, x = np.nonzero((interior > 0) & (modeled_depth > 0) & (strength > 2e-5))
        if len(x) < 18:
            return
        spans = np.column_stack((x // 3, y // 3))
        _, key = np.unique(spans, axis=0, return_inverse=True)
        indices = np.lexsort((-strength[y, x], key))
        chosen = indices[np.unique(key[indices], return_index=True)[1]]
        if len(chosen) > 320:
            chosen = chosen[np.linspace(0, len(chosen) - 1, 320, dtype=int)]
        self.pixels = np.float32(np.column_stack((x[chosen], y[chosen])))
        self.depth = modeled_depth[y[chosen], x[chosen]].astype(float) * 0.001
        self.spread = (
            max(0.10, calibration["target_p90_abs_log_disagreement"])
            if calibration
            else 0.0
        )
        self.ready = (
            len(chosen) >= 14 and np.linalg.eigvalsh(np.cov(self.pixels.T))[0] > 3
        )
        self.calibration = calibration

    def link(self, frame, scene_motion):
        from ._multiview_registration import lift, transform
        from ._scene_motion_link import image_points

        if not self.ready:
            return None
        gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        pts = self.pixels
        opts = dict(winSize=(9, 9), maxLevel=2)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, pts, None, **opts)
        rev, back, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, q, None, **opts)
        x, y = np.rint(q).astype(int).T
        h, w = gray.shape
        use = (
            (ok.ravel() > 0)
            & (back.ravel() > 0)
            & (np.linalg.norm(rev - pts, axis=1) < 0.45)
        )
        use &= (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
        x = x.clip(0, w - 1)
        y = y.clip(0, h - 1)
        inside = cv2.erode(np.uint8(frame.mask > 0), np.ones((3, 3), np.uint8))
        use &= inside[y, x] > 0
        # Verify real texture within both object masks independently of LK's
        # rectangular search windows. A moving foreground boundary cannot vote.
        offsets = np.mgrid[-2:3, -2:3].reshape(2, -1).T
        old = np.rint(pts).astype(int)
        a = (old[:, None] + offsets).clip([0, 0], [w - 1, h - 1])
        b = (np.column_stack((x, y))[:, None] + offsets).clip([0, 0], [w - 1, h - 1])
        eligible = (self.mask[a[:, :, 1], a[:, :, 0]] > 0) & (
            frame.mask[b[:, :, 1], b[:, :, 0]] > 0
        )
        count = eligible.sum(1)
        a = self.gray[a[:, :, 1], a[:, :, 0]]
        b = gray[b[:, :, 1], b[:, :, 0]]
        da = (
            a - (a * eligible).sum(1)[:, None] / np.maximum(count[:, None], 1)
        ) * eligible
        db = (
            b - (b * eligible).sum(1)[:, None] / np.maximum(count[:, None], 1)
        ) * eligible
        power = np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1)
        use &= (count >= 16) & (power > 36 * count) & ((da * db).sum(1) > 0.85 * power)
        p, q, z = pts[use], q[use], self.depth[use]
        if len(p) < 14:
            return None
        cells = np.int32(p) // 4
        held = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
        if (
            (~held).sum() < 8
            or held.sum() < 4
            or len(np.unique(cells[held], axis=0)) < 3
        ):
            return None
        if np.linalg.eigvalsh(np.cov(p[~held].T))[0] < 3:
            return None
        probes = [
            z,
            z * np.exp(self.spread),
            z * np.exp(-self.spread),
            np.full(len(z), np.median(z)),
        ]
        background = scene_motion.estimate_background(frame)
        if background is not None:
            camera = np.linalg.inv(background[0])
            if self.calibration is None:
                # Both observations have measured ranges at the same verified
                # target features. The background pose must explain their
                # metric displacement and their independent image bearings.
                points = transform(lift(p, z, self.intrinsics), camera)
                ranges = frame.depth_mm[y[use], x[use]] * 0.001
                measured = ranges > 0
                if measured.sum() < 8 or len(np.unique(cells[measured], axis=0)) < 4:
                    return None
                range_errors = abs(ranges[measured] - points[measured, 2])
                image_errors = np.linalg.norm(
                    image_points(points, self.intrinsics) - q, axis=1
                )
                range_limit = 0.004 + 0.003 * np.median(ranges[measured]) ** 2
                if (
                    np.quantile(range_errors, 0.8) > range_limit
                    or np.quantile(image_errors, 0.9) > 0.65
                ):
                    return None
                return camera, dict(
                    method="camera_motion_verified_on_visible_target_ranges",
                    source_hash=self.source,
                    target_hash=frame.evidence_hash,
                    verified_object_cells=len(np.unique(cells[measured], axis=0)),
                    metric_target_range_measured=True,
                    range_p80_mm=float(1000 * np.quantile(range_errors, 0.8)),
                    target_p90_reprojection_px=float(np.quantile(image_errors, 0.9)),
                    **background[3],
                )
            errors = []
            for distances in probes:
                points = transform(lift(p, distances, self.intrinsics), camera)
                displacement = np.linalg.norm(
                    image_points(points, self.intrinsics) - q, axis=1
                )
                errors.append(float(np.quantile(displacement, 0.90)))
            if max(errors) < 0.55 and len(np.unique(cells, axis=0)) >= 7:
                return camera, dict(
                    method="measured_camera_motion_validated_on_target_bearings",
                    source_hash=self.source,
                    target_hash=frame.evidence_hash,
                    verified_object_cells=len(np.unique(cells, axis=0)),
                    target_p90_reprojection_px=max(errors),
                    metric_target_range_measured=False,
                    **background[3],
                )
        if self.calibration is None:
            return None
        poses = []
        checks = []
        for distances in probes:
            xyz = lift(p, distances, self.intrinsics)
            ok, r, t = cv2.solvePnP(
                np.ascontiguousarray(xyz[~held]),
                np.ascontiguousarray(q[~held]),
                self.intrinsics,
                None,
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                return None
            pose = np.eye(4)
            pose[:3, :3] = cv2.Rodrigues(r)[0]
            pose[:3, 3] = t.ravel()
            xyz2 = transform(xyz[held], pose)
            if np.min(xyz2[:, 2]) <= 0:
                return None
            residual = np.linalg.norm(
                image_points(xyz2, self.intrinsics) - q[held], axis=1
            )
            checks.append(float(np.quantile(residual, 0.9)))
            poses.append(pose)
        if max(checks) > 0.65:
            return None
        primary = poses[0]
        pivot = lift(p, z, self.intrinsics).mean(0)
        max_angle = max(
            float(
                np.rad2deg(
                    np.arccos(
                        np.clip(
                            (np.trace(primary[:3, :3].T @ v[:3, :3]) - 1) / 2, -1, 1
                        )
                    )
                )
            )
            for v in poses
        )
        max_offset = max(
            float(
                np.linalg.norm(
                    (primary[:3, :3] - v[:3, :3]) @ pivot + primary[:3, 3] - v[:3, 3]
                )
            )
            for v in poses
        )
        if max_angle > 3 or max_offset > 0.006:
            return None
        return primary, dict(
            method="bounded_depth_prior_target_bearings",
            source_hash=self.source,
            target_hash=frame.evidence_hash,
            validated_regions=len(np.unique(cells[held], axis=0)),
            fit_points=int((~held).sum()),
            validation_points=int(held.sum()),
            p90_reprojection_px=max(checks),
            depth_model_rotation_spread_deg=max_angle,
            depth_model_center_spread_m=max_offset,
            metric_target_range_measured=False,
        )
