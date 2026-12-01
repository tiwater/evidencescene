"""Carry camera hypotheses across a gap and publish only upon independent surface validation."""

from collections import deque
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json

import numpy as np

from ._exterior_range_flow import MeasuredExterior, exterior_motion, reciprocal_sparse_motion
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
        sparse = reciprocal_sparse_motion(source.exterior, self.exterior)
        if sparse is not None:
            return sparse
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

    def clear(self):
        self.recent.clear()
        self.surfaces.clear()

    def update(self, frame, index, pose, get_model):
        current = CameraObservation(frame, index, pose)
        if pose is not None and index % 8:
            self.recent.append(current)
            return None, None

        recent = {obs.index: obs for obs in self.recent}
        active = {source.index for source in self.surfaces}
        computed, edges, records = {}, {}, []
        link, local = None, None

        def camera_link(previous, dest):
            pair = previous.index, dest.index
            if pair in computed:
                return computed[pair]
            estimate = dest.motion_from(previous, get_model)
            if estimate is not None:
                motion, checks = estimate
                detail = dict(**checks, current_from_source=motion.tolist())
            else:
                # A failed direct estimate can still cross short visible baselines.
                middle = recent.get((previous.index + dest.index) // 2)
                if middle is None or middle.index == previous.index:
                    computed[pair] = None
                    return None
                left = camera_link(previous, middle)
                right = camera_link(middle, dest) if left is not None else None
                if right is None:
                    computed[pair] = None
                    return None
                motion = right[0] @ left[0]
                support = min(left[1]["background_validation_inliers"],
                              right[1]["background_validation_inliers"])
                detail = dict(method="composed_measured_camera_links",
                              component_edges=[left[1]["edge_sha256"], right[1]["edge_sha256"]],
                              background_validation_inliers=support,
                              current_from_source=motion.tolist())
            edge = dict(source_frame_index=previous.index, target_frame_index=dest.index,
                        source_hash=previous.frame.evidence_hash, target_hash=dest.frame.evidence_hash,
                        **detail)
            digest = fingerprint(edge)
            edges[pair] = dict(edge, edge_sha256=digest)
            # Nested path measurements remain independently auditable in the same receipt.
            checks = dict(method=detail["method"], background_validation_inliers=detail["background_validation_inliers"],
                          edge_sha256=digest)
            computed[pair] = motion, checks
            return computed[pair]

        remaining = active.copy()
        for previous in self.recent:
            roots = previous.paths.keys() & remaining
            need_local = pose is None and previous.pose is not None and local is None
            if not roots and not need_local:
                continue
            if index - previous.index not in (1, 2, 4, 8) and not (roots and previous.index % 8 == 0):
                continue
            estimate = camera_link(previous, current)
            if estimate is None:
                continue
            motion, checks = estimate
            if need_local:
                local = current.extend(previous, motion, checks)
            for root in sorted(roots):
                path = previous.paths[root]
                record = dict(root_frame_index=root, source_frame_index=previous.index,
                              target_frame_index=index, edge_sha256=checks["edge_sha256"],
                              parent_path_sha256=path.digest, length=path.length + 1)
                digest = fingerprint(record)
                records.append(dict(record, path_sha256=digest))
                current.paths[root] = CameraPath(motion @ path.motion,
                    path.cost + 1 / checks["background_validation_inliers"], path.length + 1, digest)
            remaining.difference_update(roots)
            if not remaining and (pose is not None or local is not None):
                break

        if pose is not None:
            if index % 8 == 0 and current.surface.ready:
                self.surfaces.append(current)
                current.paths[index] = CameraPath(
                    np.eye(4), 0.0, 0, frame.evidence_hash
                )
        else:
            if (current.paths or local is not None) and current.surface.ready:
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
