"""Carry camera hypotheses across a gap and publish only upon independent surface validation."""

from collections import deque
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json

import numpy as np

from ._exterior_range_flow import MeasuredExterior, exterior_motion
from ._scene_motion_link import SceneMotionLink
from ._sparse_measured_surface import SparseSurface
from ._visible_surface import compare_surface_motion, surface_rivals


@dataclass
class CameraPath:
    motion: np.ndarray
    cost: float
    length: int
    digest: str


def fingerprint(record):
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class CameraObservation:
    def __init__(self, frame, index, pose):
        self.frame = frame
        self.index = index
        self.pose = None if pose is None else pose.copy()
        self.published_anchor = pose is not None
        self.cost = 0.0
        self.length = 0
        self.origin = index
        self.digest = frame.evidence_hash
        self.paths = {}
        self.gauge_proof = None

    @cached_property
    def surface(self):
        return SparseSurface(self.frame)

    @cached_property
    def alternatives(self):
        return surface_rivals(self.surface)

    @cached_property
    def scene(self):
        return SceneMotionLink(self.frame, cuda=True)

    @cached_property
    def exterior(self):
        return MeasuredExterior(self.frame)

    def motion_from(self, source, get_model):
        scene = self.scene
        fit = source.scene.estimate_from_features(
            self.frame,
            scene.first_gray,
            scene.first_mask,
            scene.points,
            scene.descriptors,
        )
        if fit is not None:
            return np.linalg.inv(fit[0]), dict(fit[3], method="background_sift_pnp")
        return exterior_motion(source.exterior, self.exterior, get_model)

    def extend(self, previous, motion, checks):
        self.pose = motion @ previous.pose
        self.cost = previous.cost + 1 / checks["background_validation_inliers"]
        self.origin = previous.origin
        self.length = previous.length + 1
        edge = dict(
            source_frame_index=previous.index,
            target_frame_index=self.index,
            source_hash=previous.frame.evidence_hash,
            target_hash=self.frame.evidence_hash,
            parent_path_sha256=previous.digest,
            root_frame_index=self.origin,
            length=self.length,
            current_from_source=motion.tolist(),
            **checks,
        )
        self.digest = hashlib.sha256(
            json.dumps(edge, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        return dict(edge, path_sha256=self.digest)


class CameraSurfaceReentry:
    def __init__(self):
        self.recent = deque(maxlen=8)
        self.surfaces = deque(maxlen=8)
        self.gauge_seed = None
        self.gauge_origin = None
        self.primary_interrupted = False

    def observe_primary(self, frame, index, pose):
        # This runs even while camera paths are suspended. A later continuous
        # segment cannot establish the absolute coordinate frame anew.
        if self.gauge_origin is None:
            if pose is not None:
                self.gauge_origin = (index, frame.evidence_hash)
        elif pose is None:
            self.primary_interrupted = True

    def clear(self):
        self.recent.clear()
        self.surfaces.clear()

    def update(self, frame, index, pose, get_model):
        current = CameraObservation(frame, index, pose)
        # Keep the regular checkpoints for long-range camera links. Between them,
        # a measured match to the original target can validate the issued pose
        # directly, without constructing this frame's background camera edges.
        seed = self.gauge_seed
        if (pose is not None and index % 8 and self.surfaces
                and seed is not None and current.surface.ready):
            motion = pose @ np.linalg.inv(seed.pose)
            confirmed = compare_surface_motion(seed.surface, current.surface, motion, seed.alternatives)
            if confirmed is not None:
                self.recent.append(current)
                return None, dict(edges=[], paths=[], local=None, ordinary_pose_surface_check=dict(
                    source_frame_index=seed.index, source_hash=seed.frame.evidence_hash,
                    target_frame_index=index, target_hash=frame.evidence_hash, **confirmed))
        link, local = None, None
        candidates = {}
        best_local = None
        active = {source.index for source in self.surfaces}
        for previous in self.recent:
            if index - previous.index not in (1, 2, 4, 8):
                continue
            roots = previous.paths.keys() & active
            local_needed = pose is None and previous.pose is not None
            if not roots and not local_needed:
                continue
            estimate = current.motion_from(previous, get_model)
            if estimate is None:
                continue
            motion, checks = estimate
            cost = 1 / checks["background_validation_inliers"]
            if local_needed:
                local_cost = previous.cost + cost
                if best_local is None or local_cost < best_local[0]:
                    best_local = local_cost, previous, motion, checks
            for root in roots:
                path = previous.paths[root]
                total = path.cost + cost
                if root not in candidates or total < candidates[root][0]:
                    candidates[root] = total, previous, path, motion, checks

        edges, records = {}, []
        for root, (total, previous, path, motion, checks) in sorted(candidates.items()):
            if previous.index not in edges:
                edge = dict(
                    source_frame_index=previous.index,
                    target_frame_index=index,
                    source_hash=previous.frame.evidence_hash,
                    target_hash=frame.evidence_hash,
                    current_from_source=motion.tolist(),
                    **checks,
                )
                edges[previous.index] = dict(edge, edge_sha256=fingerprint(edge))
            record = dict(
                root_frame_index=root,
                source_frame_index=previous.index,
                edge_sha256=edges[previous.index]["edge_sha256"],
                parent_path_sha256=path.digest,
                length=path.length + 1,
            )
            digest = fingerprint(record)
            records.append(dict(record, path_sha256=digest))
            current.paths[root] = CameraPath(
                motion @ path.motion, total, path.length + 1, digest
            )

        if pose is not None:
            if len(candidates) >= 2 and current.surface.ready:
                link = self.challenge_primary(current)
            if link is not None:
                current.published_anchor = False
                current.pose = None
            elif index % 8 == 0 and current.surface.ready:
                current.gauge_proof = self.certify_source(current, get_model)
                if len(self.surfaces) == self.surfaces.maxlen:
                    del self.surfaces[1]
                self.surfaces.append(current)
                current.paths[index] = CameraPath(
                    np.eye(4), 0.0, 0, frame.evidence_hash
                )
        else:
            if best_local is not None:
                _, previous, motion, checks = best_local
                local = current.extend(previous, motion, checks)
            if (candidates or best_local is not None) and current.surface.ready:
                link = self.confirm_path(current)
                if link is None and current.pose is not None:
                    link = self.confirm(current)
        self.recent.append(current)
        evidence = (
            dict(edges=list(edges.values()), paths=records, local=local)
            if records or local
            else None
        )
        return link, evidence

    def certify_source(self, current, get_model):
        # Keep one immutable observed reference across camera path interruptions.
        # Only ordinary, actually issued poses enter this method.
        seed = self.gauge_seed
        if seed is None:
            if self.gauge_origin is None or self.primary_interrupted:
                return None
            self.gauge_seed = current
            return dict(method="first_measured_gauge_source", seed=current.index,
                        seed_hash=current.frame.evidence_hash,
                        published_gauge_frame=self.gauge_origin[0],
                        published_gauge_hash=self.gauge_origin[1])
        path = current.paths.get(seed.index)
        if path is None:
            direct = current.motion_from(seed, get_model)
            if direct is None:
                return None
            motion, checks = direct
            route = dict(direct_camera_motion=motion.tolist(), direct_camera_checks=checks)
        else:
            motion = path.motion
            route = dict(path_sha256=path.digest)
        position = np.median(current.surface.samples[0][:,:3].get(),axis=0)
        distance, angle = self.disagreement(motion @ seed.pose, current.pose, position)
        if distance > .010 or angle > 5:
            return None
        evidence = compare_surface_motion(seed.surface, current.surface, motion, seed.alternatives)
        if evidence is None:
            return None
        return dict(method="measured_surface_link_to_initial_gauge", seed=seed.index,
                    seed_hash=seed.frame.evidence_hash, source_hash=current.frame.evidence_hash,
                    published_gauge_frame=self.gauge_origin[0], published_gauge_hash=self.gauge_origin[1],
                    center_distance_m=float(distance), angle_deg=float(angle), **route, **evidence)

    @staticmethod
    def disagreement(first, second, center):
        closure = first @ np.linalg.inv(second)
        angle = np.degrees(np.arccos(np.clip((np.trace(closure[:3,:3])-1)/2,-1,1)))
        distance = np.linalg.norm(closure[:3,:3] @ center + closure[:3,3] - center)
        return distance, angle

    def challenge_primary(self, current):
        # Each observed source tests the proposed camera motion and the actual
        # primary pose using the same color, contact and free-space evidence.
        if not any(s.gauge_proof is not None and s.index in current.paths for s in self.surfaces):
            return None
        proposals = []
        for source in self.surfaces:
            path = current.paths.get(source.index)
            if path is None:
                continue
            ordinary = current.pose @ np.linalg.inv(source.pose)
            competitor = np.linalg.solve(path.motion, ordinary)
            rivals = np.concatenate((source.alternatives, competitor[None]))
            evidence = compare_surface_motion(source.surface, current.surface, path.motion, rivals)
            if evidence is None:
                continue
            strength = min(evidence["fit"]["rival_margin"], evidence["validation"]["rival_margin"])
            candidate = path.motion @ source.pose
            proposals.append((strength, candidate, dict(
                source_frame_index=source.index, source_hash=source.frame.evidence_hash,
                path_sha256=path.digest, camera_edges=path.length, gauge_proof=source.gauge_proof, **evidence)))
        if len(proposals) < 2:
            return None
        center = np.median(current.surface.samples[0][:,:3].get(), axis=0)
        proposals.sort(key=lambda p:-p[0])
        for j, (_, first, witness) in enumerate(proposals):
            for _, second, other in proposals[j+1:]:
                if abs(witness["source_frame_index"] - other["source_frame_index"]) < 8:
                    continue
                if witness["gauge_proof"] is None and other["gauge_proof"] is None:
                    continue
                preferred, alternate, chosen, secondary = first, second, witness, other
                if chosen["gauge_proof"] is None:
                    preferred, alternate, chosen, secondary = second, first, other, witness
                displacement, angle = self.disagreement(preferred, alternate, center)
                if angle <= 5 and displacement <= .010:
                    return preferred, dict(method="primary_challenged_by_two_measured_surfaces",
                        target_hash=current.frame.evidence_hash, witnesses=[chosen,secondary],
                        witness_angle_deg=float(angle), witness_center_distance_m=float(displacement))
        return None

    def confirm_path(self, current):
        sources = [s for s in reversed(self.surfaces) if s.index in current.paths]
        for source in sorted(sources, key=lambda s: current.paths[s.index].cost):
            path = current.paths[source.index]
            evidence = compare_surface_motion(
                source.surface, current.surface, path.motion, source.alternatives
            )
            if evidence is not None:
                return path.motion @ source.pose, dict(
                    method="continuous_camera_path_verified_by_measured_target_surface",
                    source_frame_index=source.index,
                    source_hash=source.frame.evidence_hash,
                    target_hash=current.frame.evidence_hash,
                    root_frame_index=source.index,
                    camera_edges=path.length,
                    path_sha256=path.digest,
                    **evidence,
                )
        return None

    def confirm(self, current):
        seen = set()
        # Every witness must have had its own ordinary published pose. Unconfirmed
        # camera-path predictions alone never form a target model.
        for source in (*reversed(self.surfaces), *reversed(self.recent)):
            if source.index in seen or not source.published_anchor:
                continue
            seen.add(source.index)
            if not source.surface.ready:
                continue
            relative = current.pose @ np.linalg.inv(source.pose)
            evidence = compare_surface_motion(
                source.surface, current.surface, relative, source.alternatives
            )
            if evidence is not None:
                return current.pose.copy(), dict(
                    method="camera_path_verified_by_measured_target_surface",
                    source_frame_index=source.index,
                    source_hash=source.frame.evidence_hash,
                    target_hash=current.frame.evidence_hash,
                    root_frame_index=current.origin,
                    camera_edges=current.length,
                    path_sha256=current.digest,
                    **evidence,
                )
        return None
