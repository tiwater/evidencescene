"""Independent RGB-D feature correspondences on measured instance surfaces."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys


def owned_surface(runtime, record, entity_id):
    field, version = runtime.resolve_clearance_field_for_cursor(record.cursor)
    if field is None or version is None:
        return None
    points = field.snapshot_entity_surface_points(version).get(entity_id)
    owners = field.snapshot_entity_voxel_keys(version)
    if points is None or entity_id not in owners:
        return None
    keys = _pack_voxel_keys(np.floor(points / field.voxel_size_m))
    exclusive = np.isin(keys, owners[entity_id])
    foreign = [cells for owner, cells in owners.items() if owner != entity_id and len(cells)]
    foreign_keys = np.unique(np.concatenate(foreign)) if foreign else np.empty(0, dtype=np.int64)
    exclusive &= ~np.isin(keys, foreign_keys)
    if not exclusive.any():
        return None
    return cKDTree(points[exclusive]), foreign_keys, field.voxel_size_m


def measured_surface_mask(view, surface, tolerance):
    """Locate current depth samples on the pinned target surface, retaining other owners."""
    tree, foreign_keys, voxel_size = surface
    world = view.depth_to_world()
    mask = view.effective_valid_mask() & np.all((world >= tree.mins - tolerance)
                                                & (world <= tree.maxes + tolerance), axis=2)
    idx = np.nonzero(mask)
    points = world[idx]
    keys = _pack_voxel_keys(np.floor(points / voxel_size))
    mask[idx] = ((tree.query(points, distance_upper_bound=tolerance)[0] <= tolerance)
                 & ~np.isin(keys, foreign_keys))
    return mask


def _ratio_matches(first, second):
    neighbors = cv2.BFMatcher().knnMatch(first, second, k=2)
    return {pair[0].queryIdx: pair[0].trainIdx for pair in neighbors
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance}


def _measured_feature(view, uv, target_mask, surface, valid, tolerance, color_tolerance):
    x, y = uv
    h, w = valid.shape
    if not (2 <= x < w - 2 and 2 <= y < h - 2):
        return None
    region = np.s_[y-2:y+3, x-2:x+3]
    if target_mask is not None and not target_mask[region].all():
        return None
    if not valid[region].all() or np.ptp(view.depth_m[region]) > 2 * tolerance:
        return None
    yy, xx = np.mgrid[y-2:y+3, x-2:x+3]
    points = view.backproject_pixels(yy.ravel(), xx.ravel())
    tree, foreign_keys, voxel_size = surface
    if not np.all(tree.query(points, distance_upper_bound=tolerance)[0] <= tolerance):
        return None
    keys = _pack_voxel_keys(np.floor(points / voxel_size))
    indices = foreign_keys.searchsorted(keys)
    inside = indices < len(foreign_keys)
    if np.any(foreign_keys[indices[inside]] == keys[inside]):
        return None
    if np.max(np.std(view.rgb[region], axis=(0, 1))) <= color_tolerance:
        return None
    return points[len(points) // 2]


def observed_feature_comotion(runtime, before, after, entity_id, robot_id, effector_id, tolerance, color_tolerance):
    """Return a measured positive witness only when distinct owned regions move together."""
    if runtime is None:
        return None
    records = (before, after)
    states = [r.snapshot.entity_states_3d.get(entity_id) for r in records]
    if any(s is None or s.visibility not in ("verified", "partial") or s.is_residual
           or s.metrics.get("label_ambiguity") for s in states):
        return None
    effectors = [r.snapshot.robot_states.get(robot_id, {}).get("effectors", {}).get(effector_id, {}) for r in records]
    transforms = []
    for eff in effectors:
        pose = np.asarray(eff.get("pose_se3"))
        if (eff.get("pose_observed") is False or pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3)):
            return None
        transforms.append(pose)
    trees = [owned_surface(runtime, r, entity_id) for r in records]
    if any(tree is None for tree in trees):
        return None
    detector = cv2.SIFT_create(contrastThreshold=0.015)
    for cid in sorted(before.views.keys() & after.views.keys()):
        views = (before.views[cid], after.views[cid])
        first, last = views
        if (not all(v.has_rgb and v.sensor_clock_id and v.observation_id and v.observation_ns is not None
                    and v.sensor_clock_id == e.get("pose_clock_id") and v.observation_ns == e.get("pose_timestamp_ns")
                    for v, e in zip(views, effectors))
                or first.sensor_clock_id != last.sensor_clock_id or first.observation_ns >= last.observation_ns
                or first.observation_id == last.observation_id):
            continue
        features = [detector.detectAndCompute(cv2.cvtColor(v.rgb, cv2.COLOR_RGB2GRAY), None) for v in views]
        if any(desc is None or len(desc) < 3 for _, desc in features):
            continue
        (kp0, d0), (kp1, d1) = features
        forward, reverse = _ratio_matches(d0, d1), _ratio_matches(d1, d0)
        masks = [(v.observed_entity_masks or {}).get(entity_id) for v in views]
        valid = [v.effective_valid_mask() for v in views]
        pairs = {}
        matched_pixels = set()
        for i, j in forward.items():
            if reverse.get(j) != i:
                continue
            pixels = [tuple(np.rint(kp.pt).astype(int)) for kp in (kp0[i], kp1[j])]
            if pixels[0] in pairs or pixels[1] in matched_pixels:
                continue
            points = [_measured_feature(*args, tolerance, color_tolerance) for args in zip(views, pixels, masks, trees, valid)]
            if all(point is not None for point in points):
                pairs[pixels[0]] = points
                matched_pixels.add(pixels[1])
        if len(pairs) < 3:
            continue
        p0, p1 = np.asarray(list(pairs.values())).transpose(1, 0, 2)
        t0, t1 = transforms
        expected = (p0 - t0[:3, 3]) @ t0[:3, :3] @ t1[:3, :3].T + t1[:3, 3]
        residual = np.linalg.norm(expected - p1, axis=1)
        inliers = residual <= tolerance
        if inliers.sum() < max(3, 0.75 * len(pairs)):
            continue
        spread = np.linalg.svd(p0[inliers] - p0[inliers].mean(axis=0), compute_uv=False)
        motion = np.linalg.norm(expected[inliers] - p0[inliers], axis=1)
        if spread[1] <= tolerance or motion.min() <= 3 * tolerance:
            continue
        return {"comotion_mode": "measured_rgbd_features", "camera_id": cid,
                "observation_ids": [v.observation_id for v in views],
                "matched_surface_points": len(pairs), "comoving_surface_points": int(inliers.sum()),
                "max_patch_motion_residual_m": float(residual[inliers].max()),
                "expected_surface_motion_m": float(np.median(motion))}
    return None
