"""Check partial hand motion against range- and color-supported contact patches."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ._grasp_support import PALM, TIPS, measured_hand, target_points
from ._multiview_registration import lift, rigid


def partial_measured_hand(frame, landmarks, world):
    """Recover only in-image hand joints with consistent local skin-side ranges."""
    h, w = frame.mask.shape
    uv = landmarks * (w, h)
    pixels = np.rint(uv).astype(int)
    inside = ((pixels >= 0) & (pixels < (w, h))).all(axis=1)
    ids = np.flatnonzero(inside)
    if inside.all() or len(ids) < 8 or len(set(ids) & set(TIPS)) < 2:
        return None
    ok, r, t = cv2.solvePnP(
        world[ids], uv[ids], frame.intrinsics, None, flags=cv2.SOLVEPNP_SQPNP
    )
    if not ok or t[2, 0] <= 0:
        return None
    relative = world @ cv2.Rodrigues(r)[0].T
    measured = []
    for j in ids:
        x, y = pixels[j]
        window = np.s_[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        depth = frame.depth_mm[window] * 0.001
        values = depth[(frame.mask[window] == 0) & (depth > 0)]
        if len(values) >= 6 and np.ptp(np.percentile(values, [25, 75])) <= 0.018:
            measured.append((j, np.median(values) - relative[j, 2]))
    if len(measured) < 7:
        return None
    observed = np.array([j for j, _ in measured])
    shifts = np.array([s for _, s in measured])
    close = abs(shifts[:, None] - shifts) < 0.025
    agree = close[np.argmax(close.sum(axis=1))]
    joints = observed[agree]
    if (
        len(joints) < max(7, 0.7 * len(measured))
        or len(set(joints) & set(PALM)) < 2
        or len(set(joints) & set(TIPS)) < 2
    ):
        return None
    points = lift(
        uv[joints], np.median(shifts[agree]) + relative[joints, 2], frame.intrinsics
    )
    if np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[1] < 0.015:
        return None
    hand = np.full((len(uv), 3), np.nan)
    hand[joints] = points
    return hand


@dataclass
class ContactView:
    index: int
    hand: np.ndarray
    side: str
    pose: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    source: str


def observed_material(frame, hand):
    points = target_points(frame)
    tips = hand[TIPS]
    tips = tips[np.isfinite(tips).all(axis=1)]
    if points is None or len(tips) < 2:
        return None
    distances = np.linalg.norm(points[:, None] - tips, axis=2).min(axis=1)
    if distances.min() > 0.04:
        return None
    points = points[distances < min(0.075, np.percentile(distances, 35) + 0.02)]
    if len(points) < 12:
        return None
    projected = points @ frame.intrinsics.T
    x, y = np.rint(projected[:, :2] / projected[:, 2:]).astype(int).T
    return points, frame.color_rgb[y, x].astype(float)


def material_agreement(points, colors, target, appearance):
    import cupy as cp

    xyz = cp.asarray(points, dtype=cp.float32)[:, None] - cp.asarray(
        target, dtype=cp.float32
    )
    rgb = cp.asarray(colors, dtype=cp.float32)[:, None] - cp.asarray(
        appearance, dtype=cp.float32
    )
    distances = cp.linalg.norm(xyz, axis=2)
    nearest = cp.argmin(
        (distances / 0.018) ** 2 + (rgb * rgb).sum(axis=2) / 32**2, axis=1
    )
    indices = cp.arange(len(points))
    good = cp.asnumpy(
        (distances[indices, nearest] < 0.03)
        & (cp.abs(rgb[indices, nearest]).max(axis=1) < 40)
    )
    cells = np.floor(points / 0.008).astype(int)
    if len(np.unique(cells[good], axis=0)) < 3:
        return 0.0
    return float(good.mean())


class PartialGraspMaterial:
    def __init__(self):
        self.anchors = []

    def update(self, frame, index, landmarks, accepted, independent):
        if landmarks is None:
            self.anchors.clear()
            return None
        uv, world, side = landmarks
        self.anchors = [
            a for a in self.anchors if index - a.index <= 16 and a.side == side
        ]
        if accepted is not None:
            if not independent:
                return None
            hand = measured_hand(frame, uv, world, use_surface_consensus=True)
            surface = observed_material(frame, hand) if hand is not None else None
            if surface is not None:
                self.anchors = (
                    self.anchors
                    + [
                        ContactView(
                            index,
                            hand,
                            side,
                            accepted.copy(),
                            *surface,
                            frame.evidence_hash,
                        )
                    ]
                )[-4:]
            return None
        if len(self.anchors) < 2:
            return None
        hand = partial_measured_hand(frame, uv, world)
        surface = observed_material(frame, hand) if hand is not None else None
        if surface is None:
            return None
        common = np.isfinite(hand).all(axis=1)
        candidates = []
        for anchor in self.anchors:
            old, now = anchor.hand[common], hand[common]
            motion = rigid(old, now)
            placed = old @ motion[:3, :3].T + motion[:3, 3]
            if np.percentile(np.linalg.norm(placed - now, axis=1), 80) > 0.02:
                continue
            xyz = anchor.points @ motion[:3, :3].T + motion[:3, 3]
            forward = material_agreement(xyz, anchor.colors, *surface)
            if forward < 0.60:
                continue
            reverse = material_agreement(*surface, xyz, anchor.colors)
            if reverse >= 0.60:
                candidates.append(
                    (min(forward, reverse), motion @ anchor.pose, anchor.source)
                )
        if len(candidates) < 2:
            return None
        score, pose, _ = max(candidates, key=lambda row: row[0])
        center = np.median(surface[0], axis=0)
        local = np.linalg.solve(pose, np.r_[center, 1])
        for _, other, _ in candidates:
            turn = Rotation.from_matrix(other[:3, :3] @ pose[:3, :3].T).magnitude()
            if (
                turn > np.deg2rad(15)
                or np.linalg.norm(((other - pose) @ local)[:3]) > 0.025
            ):
                return None
        return pose, dict(
            method="measured_partial_grasp_material",
            target_hash=frame.evidence_hash,
            attachment_hashes=[c[2] for c in candidates],
            agreement=score,
            measured_joint_ids=np.flatnonzero(common).tolist(),
        )
