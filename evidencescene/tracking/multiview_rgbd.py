"""CPU and CUDA RGB-D pose backend for the registered observation SDK."""

from copy import deepcopy

import numpy as np

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from ._multiview_registration import PatchKeyframes


def _copy_row(row):
    pose = row["camera_from_object"]
    return {
        **row,
        "camera_from_object": None if pose is None else [list(r) for r in pose],
    }


def _copy_gauge(reference):
    return deepcopy(reference)


class MultiviewRgbdBackend:
    """Default pose owner for one registered camera/object observation stream.

    The tracking gauge has the camera axes and origin at successful initialization. Historical
    pose rows stay fixed; their geometry can be retired when a raw view leaves
    the bounded reference set.
    """

    def __init__(self, *, edge_refinement=True, verify_pose=False, device="auto", metric_depth_model=None):
        if edge_refinement:
            from ._multiview_edges import EdgeKeyframes

            self._tracker = EdgeKeyframes()
        else:
            self._tracker = PatchKeyframes()
        if device == "auto":
            from ._multiview_cuda import cuda_available

            device = "cuda" if cuda_available() else "cpu"
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        self.registration_device = device
        self._accelerator = None
        self._object_axes = None
        self._geometry_recovery = None
        self._geometry_anchor = None
        self._geometry_origin = None
        self._appearance_anchor = None
        self._exterior_range_hash = None
        if metric_depth_model is not None and (device != "cuda" or not edge_refinement):
            raise ValueError("metric_depth_model requires CUDA with edge refinement")
        self._bootstrap = None
        self._initial_geometry = None
        self._first_bearings = None
        self._bounded_bearings = None
        self._patch_gauge = None
        self._cycle_depth_anchor = None
        self._metric_link_evidence = None
        self._scene_anchor = None
        self._sparse_anchor = None
        self._last_measured_pose = None
        self._gap_observation = None
        self._rejected_update = None
        self._awaits_measured_link = False
        if device == "cuda":
            from ._multiview_cuda import CudaRegistration

            self._accelerator = CudaRegistration()
            self._tracker.store_descriptors = self._accelerator.store_descriptors
            self._tracker.match_descriptors = self._accelerator.match_descriptors
            self._tracker.prepare_depth = self._accelerator.prepare_depth
            self._tracker.refine = self._accelerator.direct
            if edge_refinement:
                from ._volumetric_anchor import VolumetricAnchor

                self._tracker.refine_edges = self._accelerator.edges
                self._tracker.volume = VolumetricAnchor()
                from ._metric_bootstrap import MetricBootstrap
                self._bootstrap = MetricBootstrap(metric_depth_model)
        self._bearing_recovery = None
        self._motion_hypotheses = None
        self._grasp_support = None
        self._grasp_map = None
        self._visible_surface = None
        if self._bootstrap is not None:
            from ._visible_surface import VisibleSurfaceRecovery
            self._visible_surface = VisibleSurfaceRecovery()
            import os
            hand_model = os.environ.get("EVIDENCESCENE_GRASP_HAND_MODEL")
            if hand_model:
                from ._grasp_support import GraspSupport
                self._grasp_support = GraspSupport(hand_model)
            weights = os.environ.get("EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS")
            if weights:
                from ._gap_motion_hypotheses import GapMotionHypotheses
                from ._temporal_bearing_recovery import TemporalBearingRecovery
                self._motion_hypotheses = GapMotionHypotheses(weights)
                self._bearing_recovery = TemporalBearingRecovery()
        self._witness = None
        if verify_pose:
            from ._multiview_witness import InitialViewWitness

            self._witness = InitialViewWitness(multiview=True)
        self._rows = {}
        self._ids = {}
        self._index = 0
        self._gauge_reference = None
        self._stream_key = None
        self._calibration = None
        self._last_times = None

    def track_registered(self, frame):
        if self._tracker is None:
            raise RuntimeError("pose backend is closed")
        if (
            not isinstance(frame, RegisteredBundleTrackInput)
            or len(frame.stream_key) < 7
        ):
            raise ValueError("registered camera/object stream input required")
        shape = frame.depth_mm.shape
        if (
            len(shape) != 2
            or min(shape) < 2
            or frame.color_rgb.shape != (*shape, 3)
            or frame.mask.shape != shape
            or frame.color_rgb.dtype != np.uint8
        ):
            raise ValueError("RGB, depth and mask must share a registered image grid")
        if (
            frame.intrinsics.shape != (3, 3)
            or not np.isfinite(frame.intrinsics).all()
            or min(frame.intrinsics[0, 0], frame.intrinsics[1, 1]) <= 0
        ):
            raise ValueError("invalid camera calibration")
        key = tuple(frame.stream_key)
        times = (frame.color_timestamp_ns, frame.depth_timestamp_ns)
        calibration = (frame.depth_mm.shape, frame.intrinsics.tobytes())
        if self._stream_key is not None and (
            key != self._stream_key or calibration != self._calibration
        ):
            raise ValueError("stream or calibration changed; start a new backend")
        if self._last_times and any(a <= b for a, b in zip(times, self._last_times)):
            raise ValueError("observation timestamps must advance")
        # Overlap SHA-256 evidence hashing with C++/CUDA tracking; the digest
        # is byte-identical to eager evaluation.
        frame.prefetch_evidence_hash()
        old_view = self._tracker.last
        try:
            depth = frame.depth_mm
            layer_evidence = None
            if self._object_axes is not None and self._last_measured_pose is not None:
                from ._target_range_layers import target_ranges
                depth, layer_evidence = target_ranges(frame, self._last_measured_pose[0])
            registration_depth = depth
            initial_geometry = None
            sparse_measured_origin = False
            if self._bootstrap is not None and old_view is None and not self._awaits_measured_link:
                raw = frame.mask > 0
                if raw.any() and np.count_nonzero(raw & (depth > 0)) < .30 * np.count_nonzero(raw):
                    # Try the exact existing measured-view initializer before making
                    # any use of model depth. A sparse but sufficient measured view wins.
                    import cv2
                    mask, measured = self._tracker.prepare_depth(frame.mask, depth)
                    measured_view = self._tracker.make_view(
                        cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY), mask, measured,
                        frame.intrinsics, self._tracker.pose, sensor_grid=(frame.mask, frame.depth_mm))
                    if measured_view is None:
                        depth, initial_geometry = self._bootstrap.complete(frame)
                    elif measured_view.used_distributed_gradients:
                        # A few isolated ranges can seed the first coordinate frame.
                        # Verify the metric link on a later observation before
                        # treating that sparse surface as a persistent object map.
                        initial_geometry = dict(
                            source="sparse_measured_target_gradients",
                            measured_foreground_pixels=int(np.count_nonzero(raw & (depth > 0))),
                            target_mask_pixels=int(np.count_nonzero(raw)),
                            requires_measured_pose_link=True,
                        )
                    else:
                        sparse_measured_origin = True
            pose = None
            image_only = self._bounded_bearings is not None and not np.any((frame.mask > 0) & (frame.depth_mm > 0))
            if (self._first_bearings is not None and not image_only
                    and (self._first_bearings.attempts < 8 or self._index % 8 == 0)):
                link = self._first_bearings.link(frame, verify_silhouette=self._awaits_measured_link)
                witness = self._first_bearings.range_witness
                if witness is not None and witness.frame.evidence_hash == frame.evidence_hash:
                    witness.frame_index = self._index
                if link is not None:
                    pose = self._start_measured_map(frame, link)
            if pose is None and not self._awaits_measured_link and self._rejected_update is None:
                pose = self._tracker.update_rgbd(frame.color_rgb, depth, frame.mask, frame.intrinsics,
                                                 sensor_depth_mm=registration_depth)
                if self._cycle_depth_anchor is not None:
                    if pose is not None:
                        self._cycle_depth_anchor = None
                    else:
                        link = self._link_cycle_depth(frame)
                        if link is not None:
                            pose = self._start_measured_map(frame, link)
            if (pose is None and self._sparse_anchor is not None and not self._awaits_measured_link
                    and self._rejected_update is None):
                anchor, anchor_pose = self._sparse_anchor
                if anchor.attempts < 8 or self._index % 8 == 0:
                    link = anchor.link(frame)
                    if link is not None:
                        recovered = self._start_measured_map(frame, (link[0] @ anchor_pose, link[1]))
                        if recovered is not None:
                            self._sparse_anchor = None
                            pose = recovered
            if initial_geometry is not None and initial_geometry["source"] == "metric_prior_calibrated_by_local_background":
                from ._bearing_range_support import BoundedBearingRegistration

                anchor = BoundedBearingRegistration(frame, depth, initial_geometry)
                if anchor.ready and self._bounded_bearings is None:
                    if pose is None:
                        pose = np.eye(4)
                    self._bounded_bearings = anchor, pose.copy()
            patch = None
            if (pose is None and self._bootstrap is not None and self._gauge_reference is None
                    and initial_geometry is None):
                from ._measured_patch_gauge import MeasuredPatch
                patch = MeasuredPatch(frame)
                if patch.ready:
                    initial_geometry = dict(source="measured_target_surface", source_hash=frame.evidence_hash,
                                            requires_measured_pose_link=True, **patch.measurements)
                    pose = np.eye(4)
            if pose is not None and initial_geometry is not None:
                from ._measured_gauge_link import FirstViewBearings
                self._first_bearings = FirstViewBearings(
                    frame, cuda=self._accelerator is not None,
                    get_flow_model=(self._motion_hypotheses.get_flow_model
                                    if self._motion_hypotheses is not None else None),
                )
                self._awaits_measured_link = True
                if patch is not None and patch.ready:
                    from ._measured_patch_gauge import MeasuredPatchGauge
                    self._patch_gauge = MeasuredPatchGauge(patch, self._first_bearings.scene_motion)
            if self._bootstrap is not None and self._scene_anchor is None and pose is not None:
                from ._scene_motion_link import SceneMotionLink
                if self._first_bearings is not None:
                    first_scene = self._first_bearings.scene_motion
                elif sparse_measured_origin:
                    # A valid but sparsely sampled first surface can be lost
                    # before the primary map sees another object view. Retain
                    # the original bearings for a separately validated recovery.
                    from ._measured_gauge_link import FirstViewBearings
                    anchor = FirstViewBearings(frame, cuda=self._accelerator is not None)
                    self._sparse_anchor = anchor, pose.copy()
                    first_scene = anchor.scene_motion
                else:
                    first_scene = SceneMotionLink(frame, cuda=self._accelerator is not None)
                self._scene_anchor = (first_scene, pose.copy())
            elif self._scene_anchor is not None and not self._awaits_measured_link and self._index % 8 == 0:
                if self._rejected_update is None:
                    pose = self._recover_using_scene(frame, pose)
            temporal_evidence = None
            if self._bootstrap is not None and self._last_measured_pose is not None:
                pose, temporal_evidence = self._check_motion(frame, pose)
            if pose is not None and not self._awaits_measured_link:
                self._last_measured_pose = (frame, pose.copy(), self._index)
                self._gap_observation = None
            elif temporal_evidence is not None:
                self._gap_observation = None
            elif (pose is None and self._bootstrap is not None
                  and self._last_measured_pose is not None and not self._awaits_measured_link
                  and self._rejected_update is None):
                pose, temporal_evidence = self._recover_gap(frame)
            if pose is None and self._awaits_measured_link and self._patch_gauge is not None:
                link = self._patch_gauge.link(frame)
                if link is not None:
                    pose, temporal_evidence = link
            if pose is None and self._awaits_measured_link and image_only:
                anchor, reference = self._bounded_bearings
                if anchor.source != frame.evidence_hash:
                    link = anchor.link(frame, self._first_bearings.scene_motion)
                    if link is not None:
                        pose, temporal_evidence = link[0] @ reference, link[1]
            measured_pose = pose
            axes_evidence = None
            if self._object_axes is not None and not self._awaits_measured_link:
                pose, axes_evidence = self._object_axes.update(frame, pose)
            shape_recovery = None
            if self._bootstrap is not None and self._object_axes is None and not self._awaits_measured_link:
                if pose is not None and self._appearance_anchor is None:
                    self._appearance_anchor = frame, pose.copy()
                pose, shape_recovery = self._recover_occluded_shape(frame, pose)
                if pose is None and self._appearance_anchor is not None:
                    from ._occluded_patch_link import patch_link

                    old, reference = self._appearance_anchor
                    link = patch_link(old, frame)
                    if link is not None:
                        pose, temporal_evidence = link[0] @ reference, link[1]
            if self._motion_hypotheses is not None and not self._awaits_measured_link:
                recovered, motion_evidence = self._motion_hypotheses.update(frame, measured_pose, self._index)
                if pose is None and motion_evidence is not None:
                    pose, temporal_evidence = recovered, motion_evidence
            if self._grasp_support is not None and self._object_axes is None and not self._awaits_measured_link:
                primary_pose = pose
                link = self._grasp_support.update(frame, self._index, pose)
                if primary_pose is not None and link is not None:
                    # An independently measured contact contradicted this primary.
                    # Keep the disputed pose out of the shape reference bank.
                    primary_pose = None
                if pose is not None and self._grasp_map is not None:
                    self._grasp_map.close()
                    self._grasp_map = None
                if pose is None and (self._grasp_map is not None or link is not None):
                    if self._grasp_map is None:
                        from ._grasp_submap import GraspSubmap
                        self._grasp_map = GraspSubmap(self._bootstrap.directory)
                    measured = self._grasp_map.update(frame, self._index, self._grasp_support.map_seed)
                    if measured is not None:
                        link = measured
                    if self._grasp_map.closed:
                        self._grasp_map = None
                if link is not None:
                    pose, temporal_evidence = link
                fallback = self._grasp_support.shape.update(
                    frame, self._index, self._grasp_support.landmarks, primary_pose, pose is None
                )
                if primary_pose is not None:
                    self._grasp_support.shape.clear_material_anchors()
                elif pose is None or link is not None:
                    fallback = self._grasp_support.shape.verify_material_motion(
                        frame, self._index, link if pose is not None else fallback
                    )
                if fallback is not None:
                    pose, temporal_evidence = fallback
                independently_measured = link is not None and temporal_evidence is link[1]
                partial = self._grasp_support.partial_material.update(
                    frame, self._index, self._grasp_support.landmarks, pose, independently_measured
                )
                if partial is not None:
                    pose, temporal_evidence = partial
                planar = self._grasp_support.planar.update(frame, self._index, self._grasp_support.landmarks, pose)
                if planar is not None:
                    pose, temporal_evidence = planar
            if self._visible_surface is not None and self._object_axes is None:
                stationary = self._visible_surface.update(frame, self._index, pose, self._awaits_measured_link)
                if stationary is not None:
                    pose, temporal_evidence = stationary
            restored_reference = (pose is None and temporal_evidence and temporal_evidence["method"] == "unverified_pose_jump" and self._rejected_update is None)
            if self._bearing_recovery is not None and self._motion_hypotheses is not None and not self._awaits_measured_link:
                bearing = self._bearing_recovery.update(frame, self._index, pose, self._motion_hypotheses.get_flow_model)
                if bearing is not None:
                    pose, temporal_evidence = bearing
            evidence = frame.evidence_hash
            evidence_check = (
                self._witness.check(frame, pose, self._index, evidence)
                if self._witness is not None
                else None
            )
        except Exception:
            # Registration may already have advanced its reference views.
            self.close()
            raise
        identity = f"{self._index:06d}"
        status = "not_observable" if pose is None else "candidate"
        if pose is not None and self._gauge_reference is None:
            self._initial_geometry = initial_geometry
            self._gauge_reference = dict(
                backend_frame_id=identity,
                color_timestamp_ns=str(times[0]),
                depth_timestamp_ns=str(times[1]),
                input_evidence_hash=evidence,
            )
        row = dict(
            backend_frame_id=identity,
            color_timestamp_ns=str(times[0]),
            depth_timestamp_ns=str(times[1]),
            input_evidence_hash=evidence,
            status=status,
            camera_from_object=None if pose is None else pose.tolist(),
        )
        retained = set(self._tracker.views)
        if self._tracker.last is not None:
            retained.add(self._tracker.last)
        ids = {view: value for view, value in self._ids.items() if view in retained}
        if self._tracker.last is not old_view:
            ids[self._tracker.last] = (f"{self._last_measured_pose[2]:06d}" if restored_reference else identity)
        wanted = set(ids.values())
        if self._first_bearings is not None:
            pending = self._first_bearings.range_witness
            if pending is not None and pending.frame_index is not None:
                wanted.add(f"{pending.frame_index:06d}")
        wanted.update(f"{i:06d}" for i in self._tracker.retained_anchor_indices())
        if pose is not None:
            wanted.add(identity)
        rows = {idx: value for idx, value in self._rows.items() if idx in wanted}
        if identity in wanted:
            rows[identity] = row
        history = dict(
            scope="currently_retained_backend_observations_not_complete_trajectory",
            as_of_color_timestamp_ns=str(times[0]),
            as_of_depth_timestamp_ns=str(times[1]),
            stream_key=list(key),
            tracking_gauge_reference=_copy_gauge(self._gauge_reference),
            observations=[_copy_row(value) for value in rows.values()],
            retired_backend_frame_ids=sorted(set(self._rows) - set(rows)),
            world_pose_authorized=False,
        )
        self._rows, self._ids = rows, ids
        self._stream_key, self._calibration, self._last_times = key, calibration, times
        self._index += 1
        return dict(
            schema="evidencescene.multiview-rgbd-camera-local-candidate.v1",
            **_copy_row(row),
            pose_source="multiview_rgbd",
            registration_device=self.registration_device,
            initial_geometry_evidence=_copy_gauge(self._initial_geometry),
            target_range_evidence=layer_evidence,
            shape_recovery_evidence=shape_recovery,
            rectilinear_orientation_evidence=axes_evidence,
            metric_link_evidence=_copy_gauge(self._metric_link_evidence),
            temporal_motion_evidence=_copy_gauge(temporal_evidence),
            **(
                {"appearance_depth_check": evidence_check}
                if evidence_check is not None
                else {}
            ),
            stream_key=list(key),
            camera_frame_id=key[4],
            selected_object_id=key[6],
            output_index=self._index - 1,
            object_frame_definition="initial_camera_tracking_gauge",
            tracking_gauge_reference=_copy_gauge(self._gauge_reference),
            pose_time_basis="depth_sensor_timestamp",
            world_pose_authorized=False,
            reason=None if pose is not None else ("unverified_metric_gauge_link" if self._awaits_measured_link else "insufficient_registration_support"),
            retained_pose_snapshot=history,
        )

    def _recover_occluded_shape(self, frame, pose):
        from ._rectilinear_pose import ObjectAxes, rectangles

        if self._geometry_recovery is None:
            if pose is None or (self._index > 2 and self._index % 12):
                return pose, None
            if not any(facet[4] for facet in rectangles(frame)):
                return pose, None
            # The alternate begins in the current measured camera frame. Its
            # state is bounded by the same view-retention policy as the primary.
            alternate = MultiviewRgbdBackend(
                device="cuda", edge_refinement=True, metric_depth_model=self._bootstrap.directory
            )
            alternate._object_axes = ObjectAxes()
            alternate._motion_hypotheses = None
            self._geometry_recovery = alternate
        row = self._geometry_recovery.track_registered(frame)
        candidate = row["camera_from_object"]
        if candidate is None:
            return pose, None
        candidate = np.asarray(candidate)
        if self._geometry_anchor is None:
            if pose is None or self._geometry_recovery._awaits_measured_link:
                return pose, None
            self._geometry_anchor = np.linalg.solve(candidate, pose)
            self._geometry_origin = frame.evidence_hash
        if row.get("target_range_evidence") is not None:
            self._exterior_range_hash = frame.evidence_hash
        if pose is not None or self._exterior_range_hash is None:
            return pose, None
        orientation = row.get("rectilinear_orientation_evidence")
        if orientation is None or orientation.get("method") != "observed_rectilinear_surface_axes":
            return pose, None
        return candidate @ self._geometry_anchor, dict(
            method="independent_measured_shape_recovery",
            gauge_source_hash=self._geometry_origin,
            exterior_range_hash=self._exterior_range_hash,
            target_hash=frame.evidence_hash,
            orientation=orientation,
        )

    def _new_measured_tracker(self):
        from ._multiview_edges import EdgeKeyframes

        replacement = EdgeKeyframes()
        replacement.store_descriptors = self._accelerator.store_descriptors
        replacement.match_descriptors = self._accelerator.match_descriptors
        replacement.prepare_depth = self._accelerator.prepare_depth
        replacement.refine = self._accelerator.direct
        replacement.refine_edges = self._accelerator.edges
        return replacement

    def _retain_cycle_anchor(self, replacement, witness):
        """Keep the earlier raw view in the verified gauge without revising its original output."""
        if witness.frame_index is None:
            return
        frame_id = f"{witness.frame_index:06d}"
        row = self._rows.get(frame_id)
        if row is None or row["input_evidence_hash"] != witness.frame.evidence_hash:
            return
        previous = self._new_measured_tracker()
        previous.pose = witness.pose.copy()
        previous.frame_index = witness.frame_index
        frame = witness.frame
        initialized = previous.update_rgbd(frame.color_rgb, frame.depth_mm, frame.mask, frame.intrinsics)
        if initialized is None or previous.last is None or not np.array_equal(initialized, witness.pose):
            return
        if self._motion_hypotheses is not None and witness.view is not None:
            self._cycle_depth_anchor = previous.last.raw, witness.view, witness.pose.copy(), witness.frame_index
        previous.last.raw = None
        replacement.views[:0] = previous.views
        replacement.bank[:0] = previous.bank
        replacement.edges[:0] = previous.edges
        self._ids[previous.last] = frame_id

    def _link_cycle_depth(self, frame):
        """Try the earlier verified camera after ordinary registration abstains."""
        import cv2
        from ._foreground_flow_gauge import flow_support
        from ._multiview_registration import register

        raw, target, anchor_pose, frame_index = self._cycle_depth_anchor
        if not np.any((frame.mask > 0) & (frame.depth_mm > 0)):
            return None
        gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        support, depths = self._tracker.prepare_depth(frame.mask, frame.depth_mm)
        relative = register(raw, (gray, support, depths), frame.intrinsics, self._tracker.flow)
        if relative is None:
            return None
        evidence = flow_support(target, frame, np.linalg.inv(relative),
                                self._motion_hypotheses.get_flow_model)
        if evidence is None:
            return None
        return relative @ anchor_pose, dict(method="metric_registration_verified_by_target_flow",
                                           source_frame_index=frame_index, **evidence)

    def _start_measured_map(self, frame, link, frame_index=None):
        from ._volumetric_anchor import VolumetricAnchor

        replacement = self._new_measured_tracker()
        replacement.volume = VolumetricAnchor()
        replacement.pose = link[0]
        replacement.frame_index = self._index if frame_index is None else frame_index
        pose = replacement.update_rgbd(frame.color_rgb, frame.depth_mm, frame.mask, frame.intrinsics)
        if pose is not None:
            self._cycle_depth_anchor = None
            if link[1].get("motion_cycle") is not None and self._first_bearings is not None:
                witness = self._first_bearings.range_witness
                if witness is not None:
                    self._retain_cycle_anchor(replacement, witness)
            self._tracker = replacement
            self._patch_gauge = None
            self._metric_link_evidence = link[1]
            self._first_bearings = None
            self._awaits_measured_link = False
            self._rejected_update = None
        return pose

    def _recover_gap(self, frame):
        from ._surface_recovery import surface_link
        from ._bidirectional_surface import dense_link

        previous, reference_pose, reference_index = self._gap_observation or self._last_measured_pose
        if not np.any((frame.mask > 0) & (frame.depth_mm > 0)):
            return None, None
        link = surface_link(previous, frame)
        if link is None:
            link = dense_link(previous, frame)
        if link is None:
            return None, None
        pose = link[0] @ reference_pose
        # The temporary trajectory shares the camera gauge but contributes no
        # landmarks or velocity estimates to the primary map. The next normal
        # observation can still reacquire that map independently.
        self._gap_observation = (frame, pose.copy(), self._index)
        return pose, dict(link[1], source_frame_index=reference_index,
                          primary_anchor_frame_index=self._last_measured_pose[2])

    def _check_motion(self, frame, pose):
        from ._measured_gauge_link import FirstViewBearings

        previous, reference_pose, reference_index = self._last_measured_pose
        check = self._rejected_update
        if check is None:
            if pose is None:
                return None, None
            relative = pose @ np.linalg.inv(reference_pose)
            # An unusually large one-observation rotation requests independent
            # verification. It is never sufficient grounds to reject real motion.
            if np.trace(relative[:3,:3]) >= 1 + 2*np.cos(np.pi/4):
                return pose, None
            check = FirstViewBearings(previous, cuda=self._accelerator is not None)
            import cv2
            gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
            direct = check.scene_motion.verify_target(gray, np.asarray(frame.mask > 0, np.uint8),
                                                     frame.depth_mm, np.linalg.inv(relative))
            if direct is not None:
                return pose, dict(method="large_motion_confirmed_by_target_reprojection", **direct)
        link = check.link(frame)
        if link is not None:
            corrected = self._start_measured_map(frame, (link[0] @ reference_pose, link[1]))
            if corrected is not None:
                return corrected, dict(method="reacquired_from_previous_verified_observation", **{"link":link[1]})
        reason = dict(method="unverified_pose_jump", source_hash=previous.evidence_hash,
                      target_hash=frame.evidence_hash)
        if self._rejected_update is None:
            # Discard updates already fused into the map by the rejected branch.
            # Seed only from an observation published before this frame.
            restored = self._start_measured_map(previous, (reference_pose,reason), reference_index)
            if restored is not None:
                self._tracker.frame_index = self._index + 1
                return None, reason
        self._rejected_update = check
        return None, reason

    def _recover_using_scene(self, frame, pose):
        import cv2

        anchor, reference_pose = self._scene_anchor
        if pose is not None:
            gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
            # If the object's own pose still explains independent image regions
            # and measured ranges, retain its map even when the camera moves.
            target = anchor.verify_target(gray, np.asarray(frame.mask > 0, np.uint8),
                                          frame.depth_mm, reference_pose @ np.linalg.inv(pose))
            if target is not None:
                return pose
        link = anchor.estimate(frame)
        if link is None:
            return pose
        verified = self._start_measured_map(frame, (link[0] @ reference_pose, link[1]))
        return pose if verified is None else verified

    @property
    def cuda_kernel_counts(self):
        return dict(self._accelerator.calls) if self._accelerator is not None else {}

    def close(self):
        self._visible_surface = None
        if self._grasp_map is not None:
            self._grasp_map.close()
            self._grasp_map = None
        if self._grasp_support is not None:
            self._grasp_support.close()
            self._grasp_support = None
        if self._geometry_recovery is not None:
            self._geometry_recovery.close()
        self._geometry_recovery = None
        self._geometry_anchor = None
        self._geometry_origin = None
        self._appearance_anchor = None
        self._accelerator = None
        self._object_axes = None
        self._tracker = None
        self._bearing_recovery = None
        self._motion_hypotheses = None
        self._bootstrap = None
        self._first_bearings = None
        self._bounded_bearings = None
        self._patch_gauge = None
        self._cycle_depth_anchor = None
        self._scene_anchor = None
        self._sparse_anchor = None
        self._last_measured_pose = None
        self._gap_observation = None
        self._rejected_update = None
        self._witness = None
        self._gauge_reference = None
        self._rows.clear()
        self._ids.clear()
