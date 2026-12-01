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
        return np.eye(4), dict(
            source_frame=0, source_hash="0", target_hash=frame.evidence_hash
        )

    monkeypatch.setattr(owner._flow, "_recover", recover)
    for i in range(4):
        frame = SimpleNamespace(evidence_hash=str(i))
        item = dict(
            backend_frame_id=f"{i:06d}",
            input_evidence_hash=str(i),
            color_timestamp_ns=str(i),
            depth_timestamp_ns=str(i),
            status="candidate" if i in (0, 3) else "not_observable",
            camera_from_object=np.eye(4).tolist() if i in (0, 3) else None,
        )
        backend.track_registered.return_value = dict(
            **item,
            output_index=i,
            retained_pose_snapshot=dict(observations=[item] if i in (0, 3) else []),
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
        row = dict(
            input_evidence_hash="original", camera_from_object=corrected.tolist()
        )
        flow.refresh_anchors({"000000": row})
        assert flow.origin is flow.latest
        np.testing.assert_array_equal(flow.latest[2], corrected)
        flow.refresh_anchors({"000000": {**row, "camera_from_object": None}})
        assert flow.origin is flow.latest is None
    finally:
        flow.close()
