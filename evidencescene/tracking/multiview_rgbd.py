"""CPU and CUDA RGB-D pose backend for the registered observation SDK."""

import math

import cv2
import numpy as np

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from ._grasp_reacquire import PureSensorGraspController
from ._multiview_registration import PatchKeyframes, distance


def _copy_row(row):
    pose = row["camera_from_object"]
    copied = dict(row)
    copied["camera_from_object"] = None if pose is None else [list(r) for r in pose]
    if "reentry_evidence" in row:
        copied["reentry_evidence"] = dict(row["reentry_evidence"])
    return copied


def _copy_gauge(reference):
    return None if reference is None else dict(reference)


class MultiviewRgbdBackend:
    """Default pose owner for one registered camera/object observation stream.

    The tracking gauge has the camera axes and origin at successful initialization. Historical
    pose rows stay fixed; their geometry can be retired when a raw view leaves
    the bounded reference set. On issued poses, optional reentry_evidence identifies
    the longest gap in issued poses since the controller last supported a published
    pose using its origin reference. Frame identifiers and input hashes identify
    the observations on each side of the gap.
    """

    def __init__(self, *, edge_refinement=True, verify_pose=False, device="auto"):
        self._edge_refinement = bool(edge_refinement)
        if device == "auto":
            from ._multiview_cuda import cuda_available

            device = "cuda" if cuda_available() else "cpu"
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        self.registration_device = device
        self._accelerator = None
        if device == "cuda":
            from ._multiview_cuda import CudaRegistration

            self._accelerator = CudaRegistration()
        self._tracker = self._make_fresh_tracker()
        self._grasp_controller = PureSensorGraspController(
            self._tracker, self._accelerator
        )
        self._witness = None
        if verify_pose:
            from ._multiview_witness import InitialViewWitness

            self._witness = InitialViewWitness(multiview=True)
        self._awaits_scene_link = False
        self._link_attempts = 0
        self._zero_witness_post_hits = 0
        self._consec_miss = 0
        self._moving_object_on_static_cam = False
        self._scene_gauge = None
        self._origin_scene_ref = None
        self._prev_scene_ref = None
        self._recent_scene_ref = None
        self._last_verified_pose = None
        self._rows = {}
        self._ids = {}
        self._index = 0
        self._gauge_reference = None
        self._stream_key = None
        self._calibration = None
        self._last_times = None
        self._last_published = None
        self._reentry_evidence = None

    def _make_fresh_tracker(self):
        if self._edge_refinement:
            from ._multiview_edges import EdgeKeyframes

            tracker = EdgeKeyframes()
        else:
            tracker = PatchKeyframes()
        if self._accelerator is not None:
            tracker.store_descriptors = self._accelerator.store_descriptors
            tracker.match_descriptors = self._accelerator.match_descriptors
            tracker.prepare_depth = self._accelerator.prepare_depth
            tracker.refine = self._accelerator.direct
            if self._edge_refinement:
                tracker.refine_edges = self._accelerator.edges
        return tracker

    def _start_measured_map(self, frame, link_pose, *, frame_index=None):
        was_moved = (
            self._grasp_controller is not None and self._grasp_controller.camera_moved
        ) or (
            distance(link_pose, np.eye(4)) > math.radians(0.5)
            or float(np.linalg.norm(link_pose[:3, 3])) > 0.005
        )
        replacement = self._make_fresh_tracker()
        replacement.pose = link_pose.copy()
        replacement.frame_index = self._index if frame_index is None else frame_index
        seeded = replacement.update_rgbd(
            frame.color_rgb, frame.depth_mm, frame.mask, frame.intrinsics
        )
        if (
            seeded is not None
            and replacement.last is not None
            and not replacement._sparse_init_forced
        ):
            if self._grasp_controller is not None:
                self._grasp_controller.close()
            new_ctrl = PureSensorGraspController(replacement, self._accelerator)
            new_ctrl.sync_after_reseed(
                frame.color_rgb,
                frame.depth_mm,
                frame.mask,
                frame.intrinsics,
                seeded,
                frame_idx=replacement.frame_index,
                camera_moved=was_moved,
            )
            self._tracker = replacement
            self._grasp_controller = new_ctrl
            self._awaits_scene_link = False
            self._scene_gauge = None
            return seeded
        return None

    def _materialize_scene_link(self, ref_entry, *, require_bg_depth=True):
        if ref_entry is None:
            return None
        if ref_entry[3] is False:
            return None
        if ref_entry[3] is None:
            from ._scene_motion_link import SceneMotionLink, has_scene_depth_support

            if require_bg_depth and not has_scene_depth_support(ref_entry[0]):
                ref_entry[3] = False
                return None
            link = SceneMotionLink(ref_entry[0], cuda=self._accelerator is not None)
            if require_bg_depth and not link.ready_for_gauge:
                ref_entry[3] = False
                return None
            ref_entry[3] = link
        return ref_entry[3]

    def _unique_scene_refs(self, order):
        seen = set()
        out = []
        for entry in order:
            if entry is not None and entry[2] not in seen:
                seen.add(entry[2])
                out.append(entry)
        return out

    def _recover_mid_sequence(self, frame, *, allow_object_pnp=False, current_bg=None):
        from ._scene_motion_link import extract_background_sift

        fg_depth_px = int(
            np.count_nonzero(
                (frame.mask > 0)
                & np.isfinite(frame.depth_mm)
                & (frame.depth_mm >= 80)
                & (frame.depth_mm <= 4500)
            )
        )
        if fg_depth_px >= 40:
            refs = self._unique_scene_refs(
                (self._origin_scene_ref, self._recent_scene_ref, self._prev_scene_ref)
            )
            for idx, entry in enumerate(refs):
                link = self._materialize_scene_link(entry)
                if link is None:
                    continue
                if current_bg is None:
                    current_bg = extract_background_sift(frame)
                use_obj_pnp = allow_object_pnp and idx == 0
                res = link.link(
                    frame, allow_object_pnp=use_obj_pnp, current_bg=current_bg
                )
                if res is not None:
                    if (
                        distance(res[0], np.eye(4)) > math.radians(0.5)
                        or float(np.linalg.norm(res[0][:3, 3])) > 0.005
                    ):
                        self._grasp_controller.mark_camera_moved()
                    cand_pose = res[0] @ entry[1]
                    seeded = self._start_measured_map(frame, cand_pose)
                    if seeded is not None:
                        return seeded, False, current_bg
                    return cand_pose, True, current_bg

        # Forward measured-surface check when foreground depth temporarily drops out
        for entry in self._unique_scene_refs(
            (self._recent_scene_ref, self._prev_scene_ref, self._origin_scene_ref)
        ):
            link = self._materialize_scene_link(entry)
            if link is None:
                continue
            if current_bg is None:
                current_bg = extract_background_sift(frame)
            res = link.verify_forward_gap(frame, current_bg=current_bg)
            if res is not None:
                if (
                    distance(res[0], np.eye(4)) > math.radians(0.5)
                    or float(np.linalg.norm(res[0][:3, 3])) > 0.005
                ):
                    self._grasp_controller.mark_camera_moved()
                return res[0] @ entry[1], True, current_bg
        return None, False, current_bg

    def _verify_large_jump_or_drift(self, frame, pose, current_bg):
        """Challenge >36 deg single-frame flips and periodic >20 deg cylinder-roll drift on moving cameras."""
        if self._grasp_controller.last_reacquired:
            return pose, False, current_bg, None

        from ._scene_motion_link import SceneMotionLink, extract_background_sift

        last_id_override = None
        # 1. Challenge unverified >36 deg single-frame rotation jumps
        if (
            self._last_verified_pose is not None
            and self._last_verified_pose[2] == self._index - 1
        ):
            prev_frame, prev_pose, prev_idx = self._last_verified_pose
            if distance(pose, prev_pose) > math.radians(36.0):
                if self._grasp_controller.is_frame_camera_static(frame):
                    return pose, False, current_bg, None
                prev_link = SceneMotionLink(
                    prev_frame, cuda=self._accelerator is not None
                )
                gray = (
                    current_bg[0]
                    if current_bg is not None
                    else cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
                )
                mask_u8 = (
                    current_bg[1]
                    if current_bg is not None
                    else np.asarray(frame.mask > 0, dtype=np.uint8)
                )
                direct_ok = prev_link.verify_target(
                    gray, mask_u8, frame.depth_mm, prev_pose @ np.linalg.inv(pose)
                )
                if direct_ok is not None:
                    return pose, False, current_bg, None
                recovered, is_gap, current_bg = self._recover_mid_sequence(
                    frame, allow_object_pnp=True, current_bg=current_bg
                )
                if recovered is not None:
                    return recovered, is_gap, current_bg, None
                restored = self._start_measured_map(
                    prev_frame, prev_pose, frame_index=prev_idx
                )
                if restored is not None:
                    self._tracker.frame_index = self._index + 1
                    self._grasp_controller._frame_idx = self._index + 1
                    last_id_override = f"{prev_idx:06d}"
                return None, False, current_bg, last_id_override

        # 2. Periodic scene-origin drift/cylinder-roll check on moving-camera scenes
        if (
            self._index > 0
            and self._index % 8 == 0
            and not self._moving_object_on_static_cam
            and self._origin_scene_ref is not None
        ):
            if self._grasp_controller.is_frame_camera_static(frame):
                return pose, False, current_bg, None
            origin_link = self._materialize_scene_link(self._origin_scene_ref)
            if origin_link is not None:
                origin_pose = self._origin_scene_ref[1]
                gray = (
                    current_bg[0]
                    if current_bg is not None
                    else cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
                )
                mask_u8 = (
                    current_bg[1]
                    if current_bg is not None
                    else np.asarray(frame.mask > 0, dtype=np.uint8)
                )
                still_agrees = origin_link.verify_target(
                    gray, mask_u8, frame.depth_mm, origin_pose @ np.linalg.inv(pose)
                )
                if still_agrees is None:
                    if current_bg is None:
                        current_bg = extract_background_sift(frame)
                    bg_est = origin_link.estimate_background(
                        frame, current_bg=current_bg
                    )
                    if bg_est is not None:
                        first_from_now = bg_est[0]
                        if (
                            distance(first_from_now, np.eye(4)) < math.radians(2.0)
                            and float(np.linalg.norm(first_from_now[:3, 3])) < 0.012
                            and distance(pose, origin_pose) > math.radians(30.0)
                        ):
                            self._moving_object_on_static_cam = True
                        else:
                            if (
                                distance(first_from_now, np.eye(4)) > math.radians(0.5)
                                or float(np.linalg.norm(first_from_now[:3, 3])) > 0.005
                            ):
                                self._grasp_controller.mark_camera_moved()
                            linked = origin_link.link_target(frame, bg_est)
                            if linked is not None:
                                scene_pose = linked[0] @ origin_pose
                                if distance(scene_pose, pose) > math.radians(20.0):
                                    seeded = self._start_measured_map(
                                        frame, scene_pose
                                    )
                                    if seeded is not None:
                                        return seeded, False, current_bg, None

        return pose, False, current_bg, None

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
        is_gap_pose = False
        last_id_override = None
        current_bg = None
        controller = self._grasp_controller
        previous_anchors = controller._anchors
        controller.reference_checked_pose = None
        try:
            if self._awaits_scene_link or (
                self._gauge_reference is not None
                and self._tracker.last is None
                and self._grasp_controller.has_zero_witness
            ):
                zw_pose = None
                bg_moved = True
                if self._grasp_controller.has_zero_witness:
                    zw_pose, bg_moved = self._grasp_controller.step_zero_witness(
                        frame.color_rgb, frame.depth_mm, frame.mask, frame.intrinsics
                    )
                    if bg_moved:
                        self._grasp_controller.clear_zero_witness()
                fg_d_px = int(
                    np.count_nonzero(
                        (frame.mask > 0)
                        & np.isfinite(frame.depth_mm)
                        & (frame.depth_mm >= 80)
                        & (frame.depth_mm <= 4500)
                    )
                )
                if zw_pose is not None and fg_d_px < 40:
                    self._zero_witness_post_hits += 1
                    pose = zw_pose
                    is_gap_pose = True
                elif (
                    zw_pose is None
                    and self._zero_witness_post_hits >= 1
                    and not bg_moved
                ):
                    pose = None
                elif self._awaits_scene_link:
                    self._link_attempts += 1
                    if self._link_attempts <= 8 or self._index % 4 == 0:
                        linked = self._scene_gauge.link(frame, allow_object_pnp=True)
                    else:
                        linked = None
                    if linked is not None:
                        seeded = self._start_measured_map(frame, linked[0])
                        if seeded is not None:
                            pose = seeded
                        else:
                            pose = linked[0]
                            is_gap_pose = True
                    else:
                        pose = zw_pose
                        is_gap_pose = zw_pose is not None
                else:
                    pose = zw_pose
                    is_gap_pose = zw_pose is not None
            else:
                was_uninitialized = self._gauge_reference is None
                had_sparse_pending = self._tracker._sparse_init_raw is not None
                pose = self._grasp_controller.step_rgbd(
                    frame.color_rgb, frame.depth_mm, frame.mask, frame.intrinsics
                )
                if was_uninitialized:
                    if pose is not None and self._tracker.last is not None:
                        self._origin_scene_ref = [frame, pose.copy(), self._index, None]
                    else:
                        from ._scene_motion_link import (
                            SceneMotionLink,
                            has_scene_depth_support,
                        )

                        if has_scene_depth_support(frame):
                            gauge = SceneMotionLink(
                                frame, cuda=self._accelerator is not None
                            )
                            if gauge.ready_for_gauge:
                                if pose is None:
                                    pose = np.eye(4, dtype=np.float64)
                                self._scene_gauge = gauge
                                self._awaits_scene_link = True
                                self._link_attempts = 0
                                self._origin_scene_ref = [
                                    frame,
                                    pose.copy(),
                                    self._index,
                                    gauge,
                                ]
                        if pose is not None and self._tracker.last is None:
                            is_gap_pose = True
                elif pose is None:
                    self._consec_miss += 1
                    if had_sparse_pending or (
                        not self._moving_object_on_static_cam
                        and not self._grasp_controller.is_frame_camera_static(frame)
                        and (self._consec_miss <= 6 or self._index % 4 == 0)
                    ):
                        pose, is_gap_pose, current_bg = self._recover_mid_sequence(
                            frame,
                            allow_object_pnp=had_sparse_pending,
                            current_bg=current_bg,
                        )
                    if (
                        pose is None
                        and not had_sparse_pending
                        and self._grasp_controller.camera_moved
                    ):
                        lk_pose = (
                            self._grasp_controller.try_moving_cam_textured_lk_step(
                                frame.color_rgb,
                                frame.depth_mm,
                                frame.mask,
                                frame.intrinsics,
                            )
                        )
                        if lk_pose is not None:
                            pose = lk_pose
                            is_gap_pose = False
                else:
                    pose, is_gap_pose, current_bg, last_id_override = (
                        self._verify_large_jump_or_drift(frame, pose, current_bg)
                    )

            if pose is not None:
                self._consec_miss = 0
                if (
                    is_gap_pose
                    and not self._awaits_scene_link
                    and self._tracker.last is not None
                ):
                    self._tracker.velocity = pose @ np.linalg.inv(self._tracker.pose)
                    self._tracker.pose = pose.copy()
                elif (
                    not is_gap_pose
                    and not self._awaits_scene_link
                    and self._tracker.last is not None
                ):
                    self._last_verified_pose = (frame, pose.copy(), self._index)
                    if (
                        self._recent_scene_ref is None
                        or self._index - self._recent_scene_ref[2] >= 8
                    ):
                        fg_ok = int(
                            np.count_nonzero((frame.mask > 0) & (frame.depth_mm >= 100))
                        )
                        if fg_ok >= 120:
                            bg_ok = int(
                                np.count_nonzero(
                                    (frame.mask == 0) & (frame.depth_mm >= 100)
                                )
                            )
                            if bg_ok >= 128:
                                self._prev_scene_ref = self._recent_scene_ref
                                self._recent_scene_ref = [
                                    frame,
                                    pose.copy(),
                                    self._index,
                                    None,
                                ]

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
        if pose is not None:
            checked = self._grasp_controller.reference_checked_pose
            if checked is not None and np.array_equal(checked, pose):
                self._reentry_evidence = None
            elif self._last_published is not None:
                previous, previous_hash = self._last_published
                missing = self._index - previous - 1
                # Keep the longest gap since a controller origin-reference pose
                # check. A shorter, later gap cannot erase that evidence.
                if missing > (self._reentry_evidence or {}).get("unissued_observations", 0):
                    self._reentry_evidence = dict(
                        last_frame_before_gap=f"{previous:06d}",
                        last_input_hash_before_gap=previous_hash,
                        first_frame_after_gap=identity,
                        first_input_hash_after_gap=evidence,
                        unissued_observations=missing,
                    )
            self._last_published = (self._index, evidence)
            if self._reentry_evidence is not None:
                row["reentry_evidence"] = self._reentry_evidence
                if (self._reentry_evidence["unissued_observations"] >= 4
                        and self._grasp_controller is controller):
                    # The pose can still be returned and tracked frame-to-frame.
                    # Preserve references from before this unresolved reacquisition.
                    controller._anchors = previous_anchors
        retained = set(self._tracker.views)
        if self._tracker.last is not None:
            retained.add(self._tracker.last)
        ids = {view: value for view, value in self._ids.items() if view in retained}
        if self._tracker.last is not old_view and self._tracker.last is not None:
            ids[self._tracker.last] = (
                last_id_override if last_id_override is not None else identity
            )
        wanted = set(ids.values())
        wanted.update(f"{i:06d}" for i in self._tracker.retained_anchor_indices())
        for ref_entry in (
            self._origin_scene_ref,
            self._prev_scene_ref,
            self._recent_scene_ref,
        ):
            if ref_entry is not None:
                wanted.add(f"{ref_entry[2]:06d}")
        if self._last_verified_pose is not None:
            wanted.add(f"{self._last_verified_pose[2]:06d}")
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
            reason=None if pose is not None else "insufficient_registration_support",
            retained_pose_snapshot=history,
        )

    @property
    def cuda_kernel_counts(self):
        return dict(self._accelerator.calls) if self._accelerator is not None else {}

    def close(self):
        self._scene_gauge = None
        self._origin_scene_ref = None
        self._prev_scene_ref = None
        self._recent_scene_ref = None
        self._last_verified_pose = None
        if getattr(self, "_grasp_controller", None) is not None:
            self._grasp_controller.close()
        self._grasp_controller = None
        self._tracker = None
        self._witness = None
        if self._accelerator is not None:
            self._accelerator.close()
        self._accelerator = None
        self._awaits_scene_link = False
        self._link_attempts = 0
        self._zero_witness_post_hits = 0
        self._consec_miss = 0
        self._moving_object_on_static_cam = False
        self._gauge_reference = None
        self._last_published = None
        self._reentry_evidence = None
        self._rows.clear()
        self._ids.clear()
