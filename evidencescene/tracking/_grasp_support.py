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


def measured_hand(frame, landmarks, world):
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
    for n, (x, y) in enumerate(pixels):
        window = np.s_[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        z = frame.depth_mm[window] * .001
        predicted = translation[2, 0] + relative[n, 2]
        usable = (z > 0) & (mask[window] == 0) & (abs(z - predicted) < max(.10, .30 * predicted))
        if usable.sum() >= 6:
            offsets.append(np.median(z[usable]) - relative[n, 2])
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
        self.references = []
        self.last_contact = None
        self.range_conflict = None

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
                break
        self.references = (self.references + [(hand, side, pose.copy(), bounds, source)])[-8:]

    def update(self, frame, index, pose):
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
            center, radius, _ = self.geometry
            reported_center = (pose @ center)[:3]
            surface_center = np.median(points, axis=0)
            measured_radius = np.percentile(np.linalg.norm(points - surface_center, axis=1), 90)
            if np.linalg.norm(reported_center - surface_center) < radius + measured_radius + .015:
                self.range_conflict = None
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
        method = "measured_object_range_and_observed_grasp"
        previous_conflict = None
        if pose is not None:
            # Keep the measured orientation. Correct its position only when
            # two consecutive registered frames contradict the original range
            # and the independent grasp estimate lies inside the target extent.
            if np.linalg.norm((estimate @ center)[:3] - target) > radius:
                self.range_conflict = None
                return None
            previous_conflict = self.range_conflict
            self.range_conflict = (index, frame.evidence_hash)
            if previous_conflict is None or previous_conflict[0] != index - 1:
                return None
            estimate = pose.copy()
            method = "grasp_verified_correction_to_observed_target_range"
        estimate[:3, 3] += target - (estimate @ center)[:3]
        return estimate, dict(method=method,
                              previous_range_conflict_hash=previous_conflict[1] if previous_conflict else None,
                              reference_geometry_hash=initial_hash, attachment_hashes=[motion_hash, anchor_hash],
                              target_hash=frame.evidence_hash, hand_model_sha256=MODEL_SHA256,
                              anatomical_rotation_disagreement_deg=float(disagreement),
                              contact_range_residual_m=float(distance), measured_target_rays=len(points))

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None
