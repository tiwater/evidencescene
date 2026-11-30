"""Use observed grasp motion only after a measured object track confirms attachment."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ._multiview_registration import lift, rigid


MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
PALM = [0, 5, 9, 13, 17]
DISTAL = [3, 4, 7, 8, 11, 12]
TIPS = [4, 8, 12, 16, 20]


def target_points(frame):
    """Sample at most 300 target rays with corroborating local range returns."""
    depth = frame.depth_mm
    interior = cv2.erode(np.uint8(frame.mask > 0), np.ones((3, 3), np.uint8))
    y, x = np.nonzero((interior > 0) & (depth > 0))
    if len(x) < 24:
        return None
    padded = cv2.copyMakeBorder(depth, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    center = depth[y, x].astype(np.int32)
    neighbors = sum(abs(padded[y + a, x + b].astype(np.int32) - center) < 10
                    for a in range(3) for b in range(3))
    x, y = x[neighbors >= 5], y[neighbors >= 5]
    if len(x) < 20:
        return None
    _, chosen = np.unique(np.column_stack((x // 3, y // 3)), axis=0, return_index=True)
    chosen = chosen[np.linspace(0, len(chosen) - 1, min(len(chosen), 300), dtype=int)]
    x, y = x[chosen], y[chosen]
    return lift(np.column_stack((x, y)), depth[y, x] * .001, frame.intrinsics)


def measured_hand(frame, landmarks, world, *, use_surface_consensus=False):
    height, width = frame.mask.shape
    uv = landmarks * (width, height)
    pixels = np.rint(uv).astype(int)
    if np.any(pixels < 0) or np.any(pixels >= (width, height)):
        return None
    mask = np.uint8(frame.mask > 0)
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    if min(dist[pixels[TIPS, 1], pixels[TIPS, 0]]) > 20:
        return None
    k = frame.intrinsics
    success, rotation, translation = cv2.solvePnP(world, uv, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not success or translation[2, 0] <= 0:
        return None
    relative = world @ cv2.Rodrigues(rotation)[0].T
    offsets = []
    observed = []
    for n, (x, y) in enumerate(pixels):
        window = np.s_[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        z = frame.depth_mm[window] * .001
        predicted = translation[2, 0] + relative[n, 2]
        usable = (z > 0) & (mask[window] == 0)
        if use_surface_consensus and usable.sum() >= 6 and np.ptp(np.percentile(z[usable], [25, 75])) <= .018:
            observed.append((n, np.median(z[usable]) - relative[n, 2]))
        usable &= abs(z - predicted) < max(.10, .30 * predicted)
        if usable.sum() >= 6:
            offsets.append(np.median(z[usable]) - relative[n, 2])
    # Projected hand size depends on articulation and the model's unknown scale.
    # Let independent measured palm/finger ranges resolve that ambiguity.
    if len(observed) >= 10:
        ids, shifts = map(np.asarray, zip(*observed))
        close = abs(shifts[:, None] - shifts) < .035
        chosen = close[np.argmax(close.sum(axis=1))]
        supported = set(ids[chosen])
        if (chosen.sum() >= max(10, .7 * len(observed)) and len(supported & set(PALM)) >= 3
                and len(supported & set(TIPS)) >= 2):
            xyz = lift(uv, np.median(shifts[chosen]) + relative[:, 2], k)
            radius = np.linalg.norm(xyz[5] - xyz[17])
            if .035 <= radius <= .12:
                return xyz
    if len(offsets) < 4:
        return None
    offsets = np.sort(offsets)
    agrees = abs(offsets[:, None] - offsets) < .035
    consensus = offsets[agrees[np.argmax(agrees.sum(axis=1))]]
    if len(consensus) < max(4, len(offsets) / 2):
        return None
    return lift(uv, np.median(consensus) + relative[:, 2], k)


def rotation_error(a, b):
    return np.degrees(Rotation.from_matrix(a @ b.T).magnitude())


def contact_material(points, hand):
    """Keep the measured target surface close to the observed fingertips."""
    distances = np.linalg.norm(points[:, None] - hand[TIPS], axis=2).min(axis=1)
    return points[distances < min(.06, np.percentile(distances, 25) + .01)]


def checked_contact_pose(anchor, material, hand, side, proposed, points):
    """Check a disputed object pose against independently measured grasp contact rays."""
    if anchor is None or material is None or len(material) < 12:
        return None
    old, old_side, base, _, source, motion_source = anchor
    if old_side != side:
        return None
    motion = rigid(old, hand)
    residual = np.linalg.norm(old @ motion[:3, :3].T + motion[:3, 3] - hand, axis=1)
    if np.percentile(residual, 80) > .025:
        return None
    palm = rigid(old[PALM], hand[PALM])
    distal = rigid(old[DISTAL], hand[DISTAL])
    if rotation_error(palm[:3, :3], distal[:3, :3]) > 40:
        return None
    contact = points[np.linalg.norm(points[:, None] - hand[TIPS], axis=2).min(axis=1) < .075]
    if len(contact) < 8:
        return None
    transforms = (proposed @ np.linalg.inv(base), motion)
    center = np.r_[np.median(material, axis=0), 1.]
    if np.linalg.norm(((transforms[0] - motion) @ center)[:3]) < .07:
        return None
    cells = np.floor(material / .008).astype(int)
    held = cells.sum(axis=1) % 2 == 0
    if min(len(np.unique(cells[side], axis=0)) for side in (held, ~held)) < 3:
        return None
    primary, direct = [material @ m[:3, :3].T + m[:3, 3] for m in transforms]

    def nearest(points):
        distances = np.linalg.norm(points[:, None] - contact, axis=2)
        ids = np.argmin(distances, axis=1)
        return ids, distances[np.arange(len(points)), ids]

    def partition_medians(errors):
        return [float(np.median(errors[group])) for group in (held, ~held)]

    primary_errors = partition_medians(nearest(primary)[1])
    if min(primary_errors) < .065:
        return None
    indices, direct_distances = nearest(direct)
    alternative = partition_medians(direct_distances)
    adjustment = np.zeros(3)
    if max(alternative) > .03:
        # Each disjoint set of source cells predicts a range-based translation.
        # Its prediction must improve alignment on the opposite half too.
        hints = []
        for group in (held, ~held):
            close = group & (direct_distances < .05)
            if len(np.unique(cells[close], axis=0)) < 3 or len(np.unique(indices[close])) < 3:
                return None
            hints.append(np.median(contact[indices[close]] - direct[close], axis=0))
        if max(np.linalg.norm(h) for h in hints) > .025 or np.linalg.norm(hints[0]-hints[1]) > .012:
            return None
        for hint, group in zip(hints, (~held, held)):
            error = np.median(nearest(direct[group]+hint)[1])
            if error > .025 or np.median(direct_distances[group]) - error < .005:
                return None
        adjustment = np.mean(hints, axis=0)
        alternative = partition_medians(nearest(direct+adjustment)[1])
    if any(estimate > .03 or error - estimate < .05 for error, estimate in zip(primary_errors, alternative)):
        return None
    prediction = motion @ base
    prediction[:3, 3] += adjustment
    return prediction, dict(method="measured_contact_contradicts_primary_pose",
                            attachment_hashes=[motion_source, source],
                            primary_contact_medians_m=primary_errors, grasp_contact_medians_m=alternative,
                            contact_translation_adjustment_m=adjustment.tolist(), measured_target_rays=len(contact))



class GraspSupport:
    def __init__(self, model):
        with Path(model).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError("hand landmark weights differ from the pinned model")
        self.model = str(model)
        self.detector = None
        self.last_ms = -1
        self.geometry = None
        self.anchor = None
        self.contact_material = None
        self.references = []
        self.last_contact = None
        self.origin_surface = None
        self.map_seed = None
        self.landmarks = None
        from ._grasp_shape_consensus import GraspShapeConsensus

        self.shape = GraspShapeConsensus()

    def _infer(self, frame):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if self.detector is None:
            base = BaseOptions(model_asset_path=self.model, delegate=BaseOptions.Delegate.GPU)
            opts = vision.HandLandmarkerOptions(base_options=base, running_mode=vision.RunningMode.VIDEO, num_hands=2)
            self.detector = vision.HandLandmarker.create_from_options(opts)
        # Preserve order for cameras whose timestamp resolution exceeds the detector's.
        self.last_ms = max(self.last_ms + 1, int(frame.color_timestamp_ns) // 1_000_000)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame.color_rgb))
        result = self.detector.detect_for_video(image, self.last_ms)
        if len(result.hand_landmarks) != 1:
            return None
        uv = np.array([(v.x, v.y) for v in result.hand_landmarks[0]])
        world = np.array([(v.x, v.y, v.z) for v in result.hand_world_landmarks[0]])
        self.landmarks = (uv, world, result.handedness[0][0].category_name)
        xyz = measured_hand(frame, uv, world)
        return None if xyz is None else (xyz, result.handedness[0][0].category_name)

    def _initial_geometry(self, frame, pose, points):
        y, x = np.nonzero(frame.mask)
        z = np.median(points[:, 2])
        footprint = z * max(np.ptp(x) / frame.intrinsics[0, 0], np.ptp(y) / frame.intrinsics[1, 1])
        near = points[abs(points[:, 2] - z) < max(.012, footprint)]
        if len(near) >= 12:
            center = np.median(near, axis=0)
            radius = max(.012, np.percentile(np.linalg.norm(near - center, axis=1), 90))
            self.origin_surface = np.linalg.solve(pose, np.vstack((points.T, np.ones(len(points)))))[:3].T
            self.geometry = np.linalg.solve(pose, np.r_[center, 1.]), radius, frame.evidence_hash

    def _observe(self, hand, side, pose, points, source):
        center, radius, _ = self.geometry
        if np.linalg.norm((pose @ center)[:3] - np.median(points, axis=0)) > 1.4 * radius:
            return
        bounds = np.percentile(points, [5, 95], axis=0)
        for prior_hand, prior_side, prior_pose, _, origin in self.references:
            if side != prior_side:
                continue
            motion = rigid(prior_hand, hand)
            predicted = motion @ prior_pose
            observed_travel = np.linalg.norm(((pose - prior_pose) @ center)[:3])
            observed_turn = rotation_error(pose[:3, :3], prior_pose[:3, :3])
            if observed_travel < .008 and observed_turn < 10:
                continue
            if (np.linalg.norm(((predicted - pose) @ center)[:3]) < .025
                    and rotation_error(predicted[:3, :3], pose[:3, :3]) < 25):
                self.anchor = hand, side, pose.copy(), bounds, source, origin
                self.contact_material = contact_material(points, hand)
                break
        self.references = (self.references + [(hand, side, pose.copy(), bounds, source)])[-8:]

    def update(self, frame, index, pose):
        self.landmarks = None
        self.map_seed = None
        points = target_points(frame)
        if points is None:
            return None
        if self.geometry is None and pose is not None:
            self._initial_geometry(frame, pose, points)
        if self.geometry is None:
            return None
        if self.last_contact is not None and index - self.last_contact > 4:
            self.anchor = None
            self.references.clear()
        observation = self._infer(frame)
        if observation is None:
            return None
        hand, side = observation
        span = np.linalg.norm(hand[5] - hand[17])
        distance = np.linalg.norm(points[:, None] - hand[TIPS], axis=2).min(axis=1)
        if distance.min() > max(.025, .55 * span):
            return None
        points = points[distance < max(.08, 2 * span)]
        if len(points) < 8:
            return None
        self.last_contact = index
        if pose is not None:
            checked = checked_contact_pose(self.anchor, self.contact_material, hand, side, pose, points)
            if checked is not None:
                checked[1].update(target_hash=frame.evidence_hash, hand_model_sha256=MODEL_SHA256)
                return checked
            self._observe(hand, side, pose, points, frame.evidence_hash)
            return None
        if self.anchor is None:
            return None
        old, old_side, base, bounds, anchor_hash, motion_hash = self.anchor
        if old_side != side:
            return None
        palm, fingers = rigid(old[PALM], hand[PALM]), rigid(old[DISTAL], hand[DISTAL])
        disagreement = rotation_error(palm[:3, :3], fingers[:3, :3])
        if disagreement >= 60:
            return None
        motion = rigid(old, hand)
        view = np.percentile(points, [5, 95], axis=0)
        target = view.mean(0)
        radius = max(.015, np.linalg.norm(np.ptp(bounds, axis=0)) / 2, np.linalg.norm(np.ptp(view, axis=0)) / 2)
        distance = np.linalg.norm(target - (motion[:3, :3] @ bounds.mean(0) + motion[:3, 3]))
        if distance >= 2 * radius + .015:
            return None
        center, _, initial_hash = self.geometry
        estimate = motion @ base
        from ._grasp_surface import ray_agreement

        centered = estimate.copy()
        centered[:3, 3] += target - (estimate @ center)[:3]
        direct_hits, direct_conflicts, direct_total = ray_agreement(self.origin_surface, estimate, frame)
        center_hits, center_conflicts, center_total = ray_agreement(self.origin_surface, centered, frame)
        supported = (direct_hits >= 12 and direct_hits >= .15 * direct_total
                     and direct_hits > center_hits and direct_hits - direct_conflicts > center_hits - center_conflicts)
        if not supported:
            estimate = centered
        self.map_seed = (estimate, target, dict(
            geometry_hash=initial_hash, attachment_hashes=[motion_hash, anchor_hash],
            hand_model_sha256=MODEL_SHA256, uses_direct_hand_translation=bool(supported),
            direct_hits_conflicts_valid=[direct_hits, direct_conflicts, direct_total],
            centered_hits_conflicts_valid=[center_hits, center_conflicts, center_total]))
        return estimate, dict(method="measured_object_range_and_observed_grasp",
                              uses_direct_hand_translation=bool(supported),
                              reference_geometry_hash=initial_hash, attachment_hashes=[motion_hash, anchor_hash],
                              target_hash=frame.evidence_hash, hand_model_sha256=MODEL_SHA256,
                              anatomical_rotation_disagreement_deg=float(disagreement),
                              contact_range_residual_m=float(distance), measured_target_rays=len(points))

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None
