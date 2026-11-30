"""Verify grasp motion against measured shape from both sides of an occlusion."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import _bidirectional_surface
from ._grasp_support import DISTAL, PALM, TIPS, measured_hand, partial_measured_hand, rigid, target_points


def visible_layer(points):
    if points is None or len(points) < 12:
        return None
    distances, _ = cKDTree(points).query(points, k=4)
    width = np.clip(4 * np.median(distances[:, -1]), .010, .035)
    delta = np.abs(points[:, None, 2] - points[:, 2])
    center = np.argmax((delta < width).sum(axis=1))
    layer = points[delta[center] < max(2 * width, .045)]
    return layer if len(layer) >= 12 else None


def surface_scores(xp, source, target, poses, tolerance):
    """Symmetric truncated nearest-surface agreement, in bounded GPU batches."""
    source = xp.asarray(source, dtype=xp.float32)
    target = xp.asarray(target, dtype=xp.float32)
    center = target.mean(axis=0)
    target = target - center
    target_norm = (target * target).sum(axis=1)
    result = []
    for start in range(0, len(poses), 8):
        matrices = xp.asarray(poses[start:start + 8], dtype=xp.float32)
        points = source @ matrices[:, :3, :3].transpose(0, 2, 1) + (matrices[:, :3, 3] - center)[:, None]
        squared = (points * points).sum(axis=2)[:, :, None] + target_norm - 2 * (points @ target.T)
        forward = xp.maximum(0, 1 - xp.sqrt(xp.maximum(0, squared.min(axis=2))) / (2 * tolerance)).mean(axis=1)
        reverse = xp.maximum(0, 1 - xp.sqrt(xp.maximum(0, squared.min(axis=1))) / (2 * tolerance)).mean(axis=1)
        result.append(2 * forward * reverse / xp.maximum(forward + reverse, 1e-5))
    values = xp.concatenate(result)
    return values if xp is np else xp.asnumpy(values)


@dataclass
class MaterialAnchor:
    index: int
    frame: object
    pose: np.ndarray
    evidence: dict
    surface: _bidirectional_surface.TargetSurface | None = None
    grasp: tuple | None = None

    def prepared(self):
        if self.surface is None:
            self.surface = _bidirectional_surface.TargetSurface(self.frame)
            self.frame = None
        return self.surface


class GraspShapeConsensus:
    def __init__(self):
        self.source = None
        self.center = None
        self.radius = None
        self.origin = None
        self.references = []
        self.last_contact = None
        self.last_side = None
        self.current_grasp = None
        self.material_anchors = []
        self.latest_material_anchor = None

    def clear_material_anchors(self):
        self.material_anchors.clear()
        self.latest_material_anchor = None

    def verify_material_motion(self, frame, index, accepted):
        if self.center is None:
            return accepted
        if accepted is not None:
            # Each anchor keeps its independent gauge evidence. Never extend the
            # bank with a transform that came from this bank.
            pose, evidence = accepted
            anchor = MaterialAnchor(index, frame, pose.copy(), evidence, grasp=self.current_grasp)
            self.latest_material_anchor = anchor
            if not self.material_anchors or self.material_anchors[-1].index + 3 <= index:
                self.material_anchors = (self.material_anchors + [anchor])[-3:]
            return accepted
        if not self.material_anchors:
            return None
        target = _bidirectional_surface.TargetSurface(frame)
        if not target.count:
            return None
        def candidates_for(anchors, **options):
            candidates = []
            for anchor in anchors:
                paired = _bidirectional_surface.link_surfaces(anchor.prepared(), target, **options)
                if paired is not None:
                    motion, correspondence = paired
                    candidates.append((motion @ anchor.pose, correspondence, anchor.evidence))
            return candidates

        candidates = candidates_for(reversed(self.material_anchors))
        if not candidates:
            candidates = candidates_for(reversed(self.material_anchors), clipped=True)
        if not candidates and self.latest_material_anchor is not self.material_anchors[-1]:
            # During continuous motion the most recent independent observation
            # may retain material that has already left every older view.
            latest = [self.latest_material_anchor]
            candidates = candidates_for(latest) or candidates_for(latest, clipped=True)
        if not candidates and self.current_grasp is not None:
            return self.link_from_measured_grasp(target, frame.evidence_hash)
        if not candidates:
            return None
        pose, correspondence, ancestor = max(candidates, key=lambda c: min(c[1]["forward"]["checked_cells"], c[1]["reverse"]["checked_cells"]))
        for other, _, _ in candidates:
            turn = Rotation.from_matrix(other[:3, :3] @ pose[:3, :3].T).magnitude()
            offset = np.linalg.norm(((other - pose) @ np.r_[self.center, 1])[:3])
            if turn > np.deg2rad(15) or offset > .025:
                return None
        return pose, dict(method="verified_material_link_to_grasp_pose",
                          source=ancestor, correspondence=correspondence, target_hash=frame.evidence_hash)

    def link_from_measured_grasp(self, target, evidence_hash):
        """Use measured joint motion to seed a separate target-surface registration."""
        hand, side = self.current_grasp
        anchors = list(reversed(self.material_anchors))
        if self.latest_material_anchor is not self.material_anchors[-1]:
            anchors.insert(0, self.latest_material_anchor)
        candidates = []
        for anchor in anchors:
            if anchor.grasp is None or anchor.grasp[1] != side:
                continue
            previous = anchor.grasp[0]
            ids = np.flatnonzero(np.isfinite(previous).all(axis=1) & np.isfinite(hand).all(axis=1))
            if len(ids) < 7:
                continue
            old, now = previous[ids], hand[ids]
            if min(np.linalg.svd(v-v.mean(0), compute_uv=False)[1] for v in (old, now)) < .015:
                continue
            seed = rigid(old, now)
            errors = np.linalg.norm(old @ seed[:3, :3].T + seed[:3, 3] - now, axis=1)
            if np.percentile(errors, 80) > .025:
                continue
            source = anchor.prepared()
            result = _bidirectional_surface.link_surfaces(source, target, seed=seed)
            if result is None and (source.touches_edge or target.touches_edge):
                result = _bidirectional_surface.link_surfaces(source, target, clipped=True, seed=seed)
            if result is None:
                continue
            motion, check = result
            if Rotation.from_matrix(motion[:3, :3] @ seed[:3, :3].T).magnitude() > np.deg2rad(30):
                continue
            pose = motion @ anchor.pose
            candidates.append((pose, check, anchor, ids))
        if len(candidates) < 2:
            return None
        pose, _, _, _ = candidates[0]
        for other, _, _, _ in candidates[1:]:
            angle = Rotation.from_matrix(other[:3, :3] @ pose[:3, :3].T).magnitude()
            if angle > np.deg2rad(15) or np.linalg.norm(((other-pose) @ np.r_[self.center, 1])[:3]) > .025:
                return None
        return pose, dict(method="joint_seeded_and_verified_grasp_surfaces", target_hash=evidence_hash,
                          anchors=[dict(source=a.evidence, correspondence=c, measured_joints=ids.tolist())
                                   for _, c, a, ids in candidates])

    def update(self, frame, index, landmarks, primary_pose, missing):
        self.current_grasp = None
        if self.source is None:
            if primary_pose is None:
                return None
            first = visible_layer(target_points(frame))
            if first is None:
                return None
            self.source = np.linalg.solve(primary_pose, np.vstack((first.T, np.ones(len(first)))))[:3].T
            self.center = np.median(self.source, axis=0)
            self.radius = np.percentile(np.linalg.norm(self.source - self.center, axis=1), 90)
            self.origin = frame.evidence_hash
        if self.last_contact is not None and index - self.last_contact > 4:
            self.references.clear()
        if landmarks is None:
            return None
        uv, world, side = landmarks
        if side != self.last_side:
            self.references.clear()
            self.last_side = side
        hand = measured_hand(frame, uv, world, use_surface_consensus=True)
        partial = hand is None
        if partial:
            if not missing or primary_pose is not None:
                return None
            hand = partial_measured_hand(frame, uv, world)
            if hand is None:
                return None
        visible = np.isfinite(hand).all(axis=1)
        fingers = hand[np.array(TIPS)[visible[TIPS]]]
        points = target_points(frame)
        if points is None or not len(fingers) or np.min(np.linalg.norm(points[:, None] - fingers, axis=2)) >= .055:
            return None
        self.last_contact = index
        self.current_grasp = (hand, side)
        if primary_pose is not None:
            self.references = (self.references + [(frame.evidence_hash, hand, primary_pose.copy())])[-8:]
            return None
        if not missing or len(self.references) < 3:
            return None
        target = visible_layer(points)
        if target is None:
            return None
        poses, anchors, parts = [], [], []
        target_center = np.median(target, axis=0)
        for source_hash, previous, reference in self.references:
            groups = (slice(None), PALM, DISTAL)
            if partial:
                # Each anatomical group must independently determine a rotation.
                groups = tuple(np.asarray(ids)[visible[ids]] for ids in
                               (np.arange(len(hand)), PALM, [3,4,7,8,11,12,15,16,19,20]))
            for part, ids in enumerate(groups):
                if partial and (len(ids) < 3 or np.linalg.svd(hand[ids]-hand[ids].mean(0),compute_uv=False)[1]<.008):
                    continue
                pose = rigid(previous[ids], hand[ids]) @ reference
                cloud = self.source @ pose[:3, :3].T + pose[:3, 3]
                delta = target_center - np.median(cloud, axis=0)
                if np.linalg.norm(delta) > 3 * self.radius + .045:
                    continue
                for fraction in (0, .5, 1):
                    proposed = pose.copy()
                    proposed[:3, 3] += fraction * delta
                    poses.append(proposed)
                    anchors.append(source_hash)
                    parts.append(part)
        if not poses:
            return None
        import cupy as cp

        poses = np.asarray(poses)
        scores = surface_scores(cp, self.source, target, poses, np.clip(self.radius * .25, .008, .018))
        chosen = np.argmax(scores)
        strength = scores[chosen]
        if strength < .45:
            return None
        best = poses[chosen]
        eligible = scores >= max(.35, strength - .08)
        contenders = poses[eligible]
        turns = Rotation.from_matrix(contenders[:, :3, :3] @ best[:3, :3].T).magnitude()
        separation = np.linalg.norm(((contenders - best) @ np.r_[self.center, 1])[:, :3], axis=1)
        agreeing = (turns < np.deg2rad(30)) & (separation < .035)
        accepted = np.flatnonzero(eligible)[agreeing]
        sources = sorted({anchors[i] for i in accepted})
        if len(sources) < 3 or len({parts[i] for i in accepted}) < 2 or agreeing.mean() < .7:
            return None
        method = ("visible_grasp_joints_with_measured_shape" if partial
                  else "hand_motion_with_bidirectional_measured_shape_consensus")
        return best, dict(method=method, **({"measured_joint_ids": np.flatnonzero(visible).tolist()} if partial else {}),
                          source_geometry_hash=self.origin, attachment_hashes=sources,
                          target_hash=frame.evidence_hash, surface_agreement=float(strength),
                          pose_agreement_fraction=float(agreeing.mean()))
