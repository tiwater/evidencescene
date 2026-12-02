"""Hand a registered multiview stream back to its measured map in the published gauge."""

from copy import deepcopy

import cv2
import numpy as np


def _measured_center(frame):
    interior = cv2.erode((frame.mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    y, x = np.nonzero(interior & (frame.depth_mm >= 80) & (frame.depth_mm <= 4500))
    if len(x) < 16:
        return None
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(frame.intrinsics).T
    return np.median(rays * frame.depth_mm[y, x, None] * 0.001, axis=0)


class MeasuredHandoff:
    def __init__(self, primary, alternate, primary_row, alternate_row):
        self.primary = primary
        self.alternate = alternate
        self.gauge = deepcopy(alternate_row["tracking_gauge_reference"])
        self.primary_rows = {}
        self.last_snapshot_ids = set()
        self.offset = None
        self.witness = []
        self.handoff_index = None
        self._remember(primary_row, alternate_row)

    def _remember(self, primary, published):
        wanted = {
            r["backend_frame_id"]
            for r in primary["retained_pose_snapshot"]["observations"]
        }
        self.primary_rows = {
            key: row for key, row in self.primary_rows.items() if key in wanted
        }
        self.last_snapshot_ids = {
            r["backend_frame_id"]
            for r in published["retained_pose_snapshot"]["observations"]
        }
        key = published["backend_frame_id"]
        if key in wanted and published["camera_from_object"] is not None:
            # Keep exactly the published alternate row if the primary retains this anchor.
            self.primary_rows[key] = deepcopy(
                next(
                    r
                    for r in published["retained_pose_snapshot"]["observations"]
                    if r["backend_frame_id"] == key
                )
            )

    def _check(self, frame, primary, alternate):
        p, q = primary["camera_from_object"], alternate["camera_from_object"]
        if p is None or q is None or (point := _measured_center(frame)) is None:
            self.offset = None
            self.witness.clear()
            return False
        p, q = np.array(p), np.array(q)
        evidence = dict(index=primary["output_index"], input_hash=frame.evidence_hash)
        if self.offset is not None:
            residual = (p @ self.offset) @ np.linalg.inv(q)
            angle = float(
                np.degrees(
                    np.arccos(np.clip((np.trace(residual[:3, :3]) - 1) / 2, -1, 1))
                )
            )
            mm = float(
                1000
                * np.linalg.norm(residual[:3, :3] @ point + residual[:3, 3] - point)
            )
            if angle <= 3 and mm <= 8:
                self.witness.append(dict(**evidence, angle_deg=angle, center_mm=mm))
                return len(self.witness) == 5
        self.offset = np.linalg.solve(p, q)
        self.witness = [evidence]
        return False

    def _pose(self, pose):
        return None if pose is None else (np.asarray(pose) @ self.offset).tolist()

    def _rebased(self, row):
        history = row["retained_pose_snapshot"]
        observations = []
        for entry in history["observations"]:
            key = entry["backend_frame_id"]
            if int(key) <= self.handoff_index:
                if key in self.primary_rows:
                    observations.append(deepcopy(self.primary_rows[key]))
            else:
                observations.append(
                    {
                        **entry,
                        "camera_from_object": self._pose(entry["camera_from_object"]),
                    }
                )
        ids = {r["backend_frame_id"] for r in observations}
        snapshot = {
            **history,
            "tracking_gauge_reference": deepcopy(self.gauge),
            "observations": observations,
            "retired_backend_frame_ids": sorted(self.last_snapshot_ids - ids),
        }
        self.last_snapshot_ids = ids
        self.primary_rows = {
            key: value for key, value in self.primary_rows.items() if key in ids
        }
        return {
            **row,
            "camera_from_object": self._pose(row["camera_from_object"]),
            "tracking_gauge_reference": deepcopy(self.gauge),
            "retained_pose_snapshot": snapshot,
            "initialization_handoff": dict(
                primary_from_published=self.offset.tolist(),
                observations=deepcopy(self.witness),
            ),
        }

    def track_registered(self, frame):
        primary = self.primary.track_registered(frame)
        if self.alternate is None:
            return self._rebased(primary)
        published = self.alternate.track_registered(frame)
        if (
            primary["backend_frame_id"] != published["backend_frame_id"]
            or primary["input_evidence_hash"] != published["input_evidence_hash"]
            or primary["input_evidence_hash"] != frame.evidence_hash
        ):
            raise ValueError("initialization workers used different observations")
        self._remember(primary, published)
        if self._check(frame, primary, published):
            self.handoff_index = primary["output_index"]
            self.primary_rows = {
                key: value
                for key, value in self.primary_rows.items()
                if key in self.last_snapshot_ids
            }
            alternate, self.alternate = self.alternate, None
            alternate.close()
        return published

    def close(self):
        try:
            if self.alternate is not None:
                self.alternate.close()
        finally:
            self.primary.close()
            self.alternate = None
            self.primary_rows.clear()
