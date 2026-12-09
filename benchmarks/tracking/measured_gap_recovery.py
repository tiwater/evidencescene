"""Augment registered GPU poses with measured-depth, bidirectional flow recovery."""

from copy import deepcopy

import numpy as np

from ._gap_bearings import GapBearings


class MeasuredGapRecoveryBackend:
    """Recover omissions in the coordinate frame published by a registered backend.

    The wrapped backend owns initialization, revisions and its regular poses. Only
    its actual outputs can anchor a new measurement. Closing this wrapper releases
    the wrapped backend and both retained flow references.
    """

    def __init__(self, backend, *, flow_weights):
        self._backend = backend
        self._flow = GapBearings(flow_weights)
        self._gauge = None
        self._anchors = {}
        self._supplements = {}
        self._snapshot_ids = set()

    def track_registered(self, frame):
        if self._backend is None:
            raise RuntimeError("pose backend is closed")
        try:
            row = self._backend.track_registered(frame)
            return self._update(frame, row)
        except BaseException:
            self.close()
            raise

    def _update(self, frame, row):
        frame_id = row["backend_frame_id"]
        if (
            frame_id != f"{row['output_index']:06d}"
            or row["input_evidence_hash"] != frame.evidence_hash
        ):
            raise ValueError(
                "recovery requires the current registered multiview output"
            )
        snapshot = row["retained_pose_snapshot"]
        observations = {r["backend_frame_id"]: r for r in snapshot["observations"]}
        gauge = row.get("tracking_gauge_reference")
        if self._gauge != gauge:
            self._flow.origin = self._flow.latest = None
            self._anchors.clear()
            self._supplements.clear()
            self._gauge = deepcopy(gauge)
        self._flow.refresh_anchors(observations)
        pose, evidence = self._flow.observe(
            frame, row["output_index"], row["camera_from_object"]
        )
        # An earlier measured relative transform survives only as long as its
        # target remains in scope and its source is still a valid pose.
        kept = self._flow.retained_ids
        surviving = {}
        for key, addition in self._supplements.items():
            target = observations.get(key)
            if target is None:
                continue
            if target["input_evidence_hash"] != addition["input_evidence_hash"]:
                raise ValueError("a retained target identity was reused")
            if target["camera_from_object"] is not None:
                continue
            proof = addition["gap_bearing_evidence"]
            source_id = f"{proof['source_frame']:06d}"
            source = (
                observations[source_id]
                if source_id in observations
                else self._anchors[source_id]
            )
            if source["input_evidence_hash"] != proof["source_hash"]:
                raise ValueError("a measured flow source identity was reused")
            revised = source["camera_from_object"]
            if revised is None:
                continue
            if revised != proof["source_camera_from_object"]:
                proof["source_camera_from_object"] = deepcopy(revised)
                addition["camera_from_object"] = (
                    np.asarray(proof["target_camera_from_source_camera"]) @ revised
                ).tolist()
            surviving[key] = addition
            kept.add(source_id)
        self._supplements = surviving
        self._anchors = {
            key: deepcopy(observations[key])
            if key in observations
            else self._anchors[key]
            for key in kept
        }
        if evidence is not None:
            if (
                self._anchors[f"{evidence['source_frame']:06d}"]["input_evidence_hash"]
                != evidence["source_hash"]
            ):
                raise ValueError("flow source differs from retained observation")
            row = {
                **row,
                "camera_from_object": pose.tolist(),
                "status": "candidate",
                "reason": None,
                "pose_source": "measured_gap_bearings",
                "gap_bearing_evidence": evidence,
            }
            self._supplements[frame_id] = {
                k: deepcopy(row[k])
                for k in (
                    "backend_frame_id",
                    "color_timestamp_ns",
                    "depth_timestamp_ns",
                    "input_evidence_hash",
                    "status",
                    "camera_from_object",
                    "gap_bearing_evidence",
                )
            }
        for key, anchor in self._anchors.items():
            if key not in observations:
                observations[key] = deepcopy(anchor)
        for key, addition in self._supplements.items():
            observations[key] = deepcopy(addition)
        ids = set(observations)
        snapshot = {
            **snapshot,
            "observations": [observations[k] for k in sorted(observations)],
            "retired_backend_frame_ids": sorted(self._snapshot_ids - ids),
        }
        self._snapshot_ids = ids
        return {**row, "retained_pose_snapshot": snapshot}

    def close(self):
        backend, self._backend = self._backend, None
        if backend is None:
            return
        try:
            self._flow.close()
        finally:
            self._anchors.clear()
            self._supplements.clear()
            self._snapshot_ids.clear()
            backend.close()
