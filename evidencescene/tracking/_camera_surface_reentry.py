"""Carry camera hypotheses across a gap and publish only upon independent surface validation."""

from collections import deque
from functools import cached_property
import hashlib
import json

import numpy as np

from ._exterior_range_flow import MeasuredExterior, exterior_motion
from ._scene_motion_link import SceneMotionLink
from ._sparse_measured_surface import SparseSurface
from ._visible_surface import compare_surface_motion, surface_rivals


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

    def clear(self):
        self.recent.clear()
        self.surfaces.clear()

    def update(self, frame, index, pose, get_model):
        current = CameraObservation(frame, index, pose)
        link, edge = None, None
        if pose is not None:
            if index % 8 == 0 and current.surface.ready:
                self.surfaces.append(current)
        else:
            best = None
            for previous in self.recent:
                if index - previous.index not in (1, 2, 4, 8) or previous.pose is None:
                    continue
                estimate = current.motion_from(previous, get_model)
                if estimate is None:
                    continue
                motion, checks = estimate
                cost = previous.cost + 1 / checks["background_validation_inliers"]
                if best is None or cost < best[0]:
                    best = cost, previous, motion, checks
            if best is not None:
                _, previous, motion, checks = best
                edge = current.extend(previous, motion, checks)
                if current.surface.ready:
                    link = self.confirm(current)
        self.recent.append(current)
        return link, edge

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
