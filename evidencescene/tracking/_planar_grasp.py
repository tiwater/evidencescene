"""Test grasp rotation against a measured foreground plane and the original object observation."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ._grasp_support import TIPS, measured_hand, target_points
from ._multiview_registration import rigid
from ._partial_grasp_material import partial_measured_hand
from ._planar_material import samples, align
from ._planar_origin import check_origin
from ._planar_translation import refine


def plane(mask, depth, k):
    y, x = np.nonzero(mask & (depth > 0))
    if len(x) < 48:
        return None
    ix = np.linspace(0, len(x) - 1, min(600, len(x)), dtype=int)
    z = depth[y[ix], x[ix]] * 0.001
    xyz = np.column_stack(
        ((x[ix] - k[0, 2]) * z / k[0, 0], (y[ix] - k[1, 2]) * z / k[1, 1], z)
    )
    rng = np.random.default_rng(3101)
    triples = xyz[rng.integers(len(z), size=(144, 3))]
    n = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-5
    if not ok.any():
        return None
    n = n[ok] / norm[ok, None]
    b = (n * triples[ok, 0]).sum(1)
    inside = np.abs(xyz @ n.T - b) < 0.004
    best = inside[:, inside.sum(0).argmax()]
    if best.mean() < 0.4:
        return None
    pixels = np.column_stack((x[ix][best], y[ix][best]))
    pixel_spread = np.linalg.svd(pixels - pixels.mean(0), compute_uv=False)
    if pixel_spread[1] / np.sqrt(len(pixels)) < 1:
        return None
    chosen = xyz[best]
    center = chosen.mean(0)
    _, s, vh = np.linalg.svd(chosen - center, full_matrices=False)
    if s[1] / np.sqrt(len(chosen)) < 0.005:
        return None
    return vh[-1], float(best.mean()), center


@dataclass
class Anchor:
    index: int
    evidence: str
    hand: np.ndarray
    side: str
    pose: np.ndarray
    normal: np.ndarray
    contact: np.ndarray
    material: tuple


def observation(frame, landmarks):
    uv, world, side = landmarks
    hand = measured_hand(frame, uv, world, use_surface_consensus=True)
    if hand is None:
        hand = partial_measured_hand(frame, uv, world)
    if hand is None:
        return None
    surface = target_points(frame)
    if surface is None:
        return None
    tips = hand[TIPS]
    tips = tips[np.isfinite(tips).all(axis=1)]
    if len(tips) < 2:
        return None
    distances = np.linalg.norm(surface[:, None] - tips, axis=2).min(axis=1)
    contact = surface[distances < 0.075]
    if len(contact) < 6 or distances.min() > 0.045:
        return None
    return hand, side, contact


def supporting_plane(frame, surround):
    mask = np.uint8(frame.mask > 0)
    if surround:
        selected = (cv2.dilate(mask, np.ones((27, 27), np.uint8)) > 0) & (
            cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0
        )
    else:
        selected = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    return plane(selected, frame.depth_mm, frame.intrinsics)


def make_anchor(frame, index, pose, landmarks):
    observed = observation(frame, landmarks)
    if observed is None:
        return None
    hand, side, contact = observed
    fit = supporting_plane(frame, True)
    if fit is None:
        return None
    normal = fit[0]
    material = samples(frame, normal, np.median(contact, axis=0))
    if material is None:
        return None
    return Anchor(
        index, frame.evidence_hash, hand, side, pose, normal, contact, material
    )


def shared_motion(old, new):
    common = np.isfinite(old).all(axis=1) & np.isfinite(new).all(axis=1)
    if common.sum() < 8:
        return None
    motion = rigid(old[common], new[common])
    residual = np.linalg.norm(
        old[common] @ motion[:3, :3].T + motion[:3, 3] - new[common], axis=1
    )
    return motion, float(np.percentile(residual, 80))


class PlanarGraspRecovery:
    def __init__(self):
        self.origin = None
        self.recent = deque(maxlen=8)
        self.anchor = None
        self.previous_normal = None
        self.verified_view = None

    def verify_orientation(self, frame, index, candidate, validation):
        if not validation["absolute"]:
            return None
        if validation["rival_margin"] >= 0.06:
            initial_pose = self.origin[1]
            turn = Rotation.from_matrix(candidate[:3, :3] @ initial_pose[:3, :3].T)
            if turn.magnitude() >= np.deg2rad(15):
                self.verified_view = frame, index, candidate.copy()
            return {"orientation_reference": self.origin[0].evidence_hash}
        if self.verified_view is None:
            return None
        witness, source_index, reference = self.verified_view
        if not 0 < index - source_index <= 16:
            self.verified_view = None
            return None
        check = check_origin(
            witness, frame, frame.intrinsics, reference @ np.linalg.inv(candidate)
        )
        if check is None or not check["absolute"] or check["rival_margin"] < 0.06:
            return None
        return {
            "orientation_reference": witness.evidence_hash,
            "recent_view_check": check,
        }

    def update(self, frame, index, landmarks, pose):
        if index == 0 and pose is not None:
            self.origin = frame, pose.copy()
        if self.origin is None:
            return None
        if pose is not None:
            if landmarks is not None:
                self.recent.append((frame, index, pose.copy(), landmarks))
            self.anchor = None
            self.previous_normal = None
            self.verified_view = None
            return None
        if landmarks is None:
            return None
        if self.anchor is None:
            while self.recent:
                entry = self.recent.pop()
                if index - entry[1] > 64:
                    self.recent.clear()
                    return None
                self.anchor = make_anchor(*entry)
                if self.anchor is not None:
                    self.previous_normal = self.anchor.hand, self.anchor.normal
                    self.recent.clear()
                    break
        anchor = self.anchor
        if anchor is None or index - anchor.index > 64 or landmarks[2] != anchor.side:
            return None
        observed = observation(frame, landmarks)
        if observed is None:
            return None
        hand = observed[0]
        direct = shared_motion(anchor.hand, hand)
        previous, normal = self.previous_normal
        incremental = shared_motion(previous, hand)
        if direct is None or direct[1] > 0.030 or incremental is None:
            return None
        fit = supporting_plane(frame, False)
        if fit is None:
            return None
        current_normal, _, center = fit
        expected = incremental[0][:3, :3] @ normal
        if current_normal @ expected < 0:
            current_normal = -current_normal
        self.previous_normal = hand, current_normal
        motion = direct[0]
        predicted = motion[:3, :3] @ anchor.normal
        axis = np.cross(predicted, current_normal)
        magnitude = np.linalg.norm(axis)
        if magnitude < 1e-9 and predicted @ current_normal < 0:
            return None
        angle = np.arctan2(magnitude, predicted @ current_normal)
        rotation = Rotation.from_rotvec(
            axis * angle / max(magnitude, 1e-12)
        ).as_matrix()
        pivot = np.median(anchor.contact @ motion[:3, :3].T + motion[:3, 3], axis=0)
        corrected = motion.copy()
        corrected[:3, :3] = rotation @ motion[:3, :3]
        corrected[:3, 3] = pivot + rotation @ (motion[:3, 3] - pivot)
        visible = samples(frame, current_normal, center)
        if visible is None:
            return None
        placement = align(anchor.material, visible, corrected)
        if placement is None or not placement[1]["checked"]:
            return None
        first, origin_pose = self.origin
        candidate = placement[0] @ anchor.pose
        from_origin = candidate @ np.linalg.inv(origin_pose)
        initial = check_origin(
            first, frame, frame.intrinsics, np.linalg.inv(from_origin)
        )
        if initial is None or not initial["absolute"]:
            return None
        refined = refine(first, frame, frame.intrinsics, from_origin)
        validation = initial
        if refined is not None:
            updated = check_origin(
                first, frame, frame.intrinsics, np.linalg.inv(refined[0])
            )
            if updated is not None and updated["absolute"]:
                candidate = refined[0] @ origin_pose
                validation = updated
        orientation = self.verify_orientation(frame, index, candidate, validation)
        if orientation is None:
            return None
        return candidate, dict(
            **orientation,
            method="verified_planar_grasp",
            initial_hash=first.evidence_hash,
            attachment_hash=anchor.evidence,
            target_hash=frame.evidence_hash,
            held_material=placement[1],
            initial_view=validation,
        )
