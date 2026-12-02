from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from evidencescene.tracking import MeasuredGapRecoveryBackend


def test_retains_real_flow_source_and_never_reuses_recovered_pose(
    tmp_path, monkeypatch
):
    backend = Mock()
    owner = MeasuredGapRecoveryBackend(backend, flow_weights=tmp_path / "unused")

    def recover(frame):
        assert owner._flow.latest[0] == 0
        return np.eye(4), {
            "source_frame": 0,
            "source_hash": "0",
            "target_hash": frame.evidence_hash,
        }

    monkeypatch.setattr(owner._flow, "_recover", recover)
    for i in range(4):
        frame = SimpleNamespace(evidence_hash=str(i))
        item = {
            "backend_frame_id": f"{i:06d}",
            "input_evidence_hash": str(i),
            "color_timestamp_ns": str(i),
            "depth_timestamp_ns": str(i),
            "status": "candidate" if i in (0, 3) else "not_observable",
            "camera_from_object": np.eye(4).tolist() if i in (0, 3) else None,
        }
        backend.track_registered.return_value = dict(
            **item,
            output_index=i,
            retained_pose_snapshot={"observations": [item] if i in (0, 3) else []},
        )
        r = owner.track_registered(frame)
        snap = r["retained_pose_snapshot"]
        assert {x["backend_frame_id"] for x in snap["observations"]} == {
            "000000",
            f"{i:06d}",
        }
        if i in (1, 2):
            assert r["gap_bearing_evidence"]["source_hash"] == "0"
            assert r["camera_from_object"] == np.eye(4).tolist()
            snap["observations"][0]["input_evidence_hash"] = "caller mutation"
        if i >= 2:
            assert f"{i - 1:06d}" in snap["retired_backend_frame_ids"]
    owner.close()
    owner.close()
    backend.close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        owner.track_registered(frame)


def test_flow_applies_source_revision_and_revocation(tmp_path):
    from evidencescene.tracking._gap_bearings import GapBearings

    flow = GapBearings(tmp_path / "unused")
    try:
        frame = SimpleNamespace(evidence_hash="original")
        flow.observe(frame, 0, np.eye(4))
        corrected = np.eye(4)
        corrected[0, 3] = 0.025
        row = {
            "input_evidence_hash": "original",
            "camera_from_object": corrected.tolist(),
        }
        flow.refresh_anchors({"000000": row})
        assert flow.origin is flow.latest
        np.testing.assert_array_equal(flow.latest[2], corrected)
        flow.refresh_anchors({"000000": {**row, "camera_from_object": None}})
        assert flow.origin is flow.latest is None
    finally:
        flow.close()


@pytest.mark.parametrize("withdraw", ["source", "target"])
def test_retained_recovery_tracks_revisions_without_resurrecting_poses(
    tmp_path, monkeypatch, withdraw
):
    parent = Mock()
    owner = MeasuredGapRecoveryBackend(parent, flow_weights=tmp_path / "unused")
    initial = np.eye(4)
    relative = np.eye(4)
    relative[:2, :2] = [[0, -1], [1, 0]]
    relative[0, 3] = 0.2

    def item(index, pose):
        return {
            "backend_frame_id": f"{index:06d}",
            "input_evidence_hash": str(index),
            "color_timestamp_ns": str(index),
            "depth_timestamp_ns": str(index),
            "status": "candidate" if pose is not None else "not_observable",
            "camera_from_object": None if pose is None else pose.tolist(),
        }

    def step(index, pose, previous):
        current = item(index, pose)
        parent.track_registered.return_value = dict(
            **current,
            output_index=index,
            retained_pose_snapshot={"observations": [*previous, current]},
        )
        snap = owner.track_registered(SimpleNamespace(evidence_hash=str(index)))[
            "retained_pose_snapshot"
        ]
        return {r["backend_frame_id"]: r for r in snap["observations"]}

    def recover(frame):
        index, source, base = owner._flow.latest
        return relative @ base, {
            "source_frame": index,
            "source_hash": source.evidence_hash,
            "target_hash": frame.evidence_hash,
            "source_camera_from_object": base.tolist(),
            "target_camera_from_source_camera": relative.tolist(),
        }

    monkeypatch.setattr(owner._flow, "_recover", recover)
    try:
        step(0, initial, [])
        step(1, initial, [])
        got = step(2, None, [item(1, initial)])
        np.testing.assert_allclose(got["000002"]["camera_from_object"], relative)
        # A later real image replaces source 1 as the most recent flow image.
        got = step(3, initial, [item(2, None)])
        assert "000001" in got
        revised = initial.copy()
        revised[0, 3] = 0.03
        got = step(4, initial, [item(1, revised), item(2, None)])
        np.testing.assert_allclose(
            got["000002"]["camera_from_object"], relative @ revised
        )
        assert (
            got["000002"]["gap_bearing_evidence"]["source_camera_from_object"]
            == revised.tolist()
        )
        if withdraw == "source":
            got = step(5, initial, [item(1, None), item(2, None)])
            assert got["000002"]["camera_from_object"] is None
        else:
            got = step(5, initial, [item(1, revised), item(2, initial)])
            assert "gap_bearing_evidence" not in got["000002"]
        got = step(6, initial, [item(1, revised), item(2, None)])
        assert got["000002"]["camera_from_object"] is None
    finally:
        owner.close()
