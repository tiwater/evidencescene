"""CPU and CUDA RGB-D pose backend for the registered observation SDK."""

from copy import deepcopy

import numpy as np

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from ._multiview_registration import PatchKeyframes


class MultiviewRgbdBackend:
    """Default pose owner for one registered camera/object observation stream.

    The tracking gauge has the initial camera's axes and origin. Historical
    pose rows stay fixed; their geometry can be retired when a raw view leaves
    the bounded reference set.
    """

    def __init__(self, *, edge_refinement=True, verify_pose=False, device="auto"):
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
        if device == "cuda":
            from ._multiview_cuda import CudaRegistration

            self._accelerator = CudaRegistration()
            self._tracker.store_descriptors = self._accelerator.store_descriptors
            self._tracker.match_descriptors = self._accelerator.match_descriptors
            self._tracker.prepare_depth = self._accelerator.prepare_depth
            self._tracker.refine = self._accelerator.direct
            if edge_refinement:
                self._tracker.refine_edges = self._accelerator.edges
        self._witness = None
        if verify_pose:
            from ._multiview_witness import InitialViewWitness

            self._witness = InitialViewWitness(multiview=True)
        self._rows = {}
        self._ids = {}
        self._index = 0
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
        evidence = frame.evidence_hash
        old_view = self._tracker.last
        try:
            pose = self._tracker.update(frame)
            recovered = False
            if pose is None and old_view is not None and old_view.raw is not None:
                import cv2
                from ._flow_recovery import recover_visible_motion

                mask, depth = self._tracker.prepare_depth(frame.mask, frame.depth_mm)
                gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
                motion = recover_visible_motion(
                    old_view.raw,
                    (gray, mask, depth),
                    old_view.intrinsics,
                    frame.intrinsics,
                )
                if motion is not None:
                    pose = motion @ old_view.pose
                    recovered = True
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
            ids[self._tracker.last] = identity
        wanted = set(ids.values())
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
            observations=deepcopy(list(rows.values())),
            retired_backend_frame_ids=sorted(set(self._rows) - set(rows)),
            world_pose_authorized=False,
        )
        self._rows, self._ids = rows, ids
        self._stream_key, self._calibration, self._last_times = key, calibration, times
        self._index += 1
        return dict(
            schema="evidencescene.multiview-rgbd-camera-local-candidate.v1",
            **deepcopy(row),
            **({"registration_method": "verified_backward_flow"} if recovered else {}),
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
            pose_time_basis="depth_sensor_timestamp",
            world_pose_authorized=False,
            reason=None if pose is not None else "insufficient_registration_support",
            retained_pose_snapshot=history,
        )

    @property
    def cuda_kernel_counts(self):
        return dict(self._accelerator.calls) if self._accelerator is not None else {}

    def close(self):
        self._accelerator = None
        self._tracker = None
        self._witness = None
        self._rows.clear()
        self._ids.clear()
