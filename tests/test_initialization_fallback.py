from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evidencescene.tracking import InitializationFallbackBackend


def backend(*poses):
    worker = Mock()
    worker.track_registered.side_effect = [
        {"camera_from_object": pose} for pose in poses
    ]
    return worker


@pytest.mark.parametrize(
    "primary_pose,alternate_pose,owner",
    [(1, 2, "primary"), (None, 2, "alternate"), (None, None, "primary")],
)
def test_first_observation_has_one_owner(primary_pose, alternate_pose, owner):
    primary = backend(primary_pose, 3)
    alternate = backend(alternate_pose, 4)
    factory = Mock(return_value=alternate)
    stream = InitializationFallbackBackend(primary, factory)
    a, b = (SimpleNamespace(evidence_hash=h) for h in ("first", "second"))
    first = stream.track_registered(a)
    assert first["camera_from_object"] == (
        alternate_pose if owner == "alternate" else primary_pose
    )
    assert factory.call_count == int(primary_pose is None)
    first["initialization_choice"]["source_hash"] = "edited"
    second = stream.track_registered(b)
    assert second["camera_from_object"] == (4 if owner == "alternate" else 3)
    assert second["initialization_choice"] == dict(
        source_hash="first",
        selected=owner,
        primary_issued=primary_pose is not None,
        alternate_issued=alternate_pose is not None if primary_pose is None else None,
    )
    assert primary.track_registered.call_args_list[0].args == (a,)
    if primary_pose is None:
        assert alternate.track_registered.call_args_list[0].args == (a,)
    stream.close()
    stream.close()
    assert primary.close.call_count == 1
    assert alternate.close.call_count == int(primary_pose is None)
    with pytest.raises(RuntimeError):
        stream.track_registered(b)


def test_failed_alternate_closes_both_backends():
    primary, alternate = backend(None), Mock()
    alternate.track_registered.side_effect = RuntimeError("CUDA failure")
    stream = InitializationFallbackBackend(primary, lambda: alternate)
    with pytest.raises(RuntimeError, match="CUDA failure"):
        stream.track_registered(SimpleNamespace(evidence_hash="first"))
    primary.close.assert_called_once()
    alternate.close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        stream.track_registered(SimpleNamespace(evidence_hash="next"))


def test_handoff_preserves_original_gauge_and_snapshot():
    import numpy as np

    def pose(x):
        matrix = np.eye(4)
        matrix[0, 3] = x
        return matrix.tolist()

    class Worker:
        def __init__(self, primary):
            self.primary = primary
            self.history = []
            self.calls = 0
            self.closed = False

        def track_registered(self, frame):
            assert not self.closed
            i = self.calls
            self.calls += 1
            returned = (
                None
                if self.primary and i in (0, 9)
                else pose(i * 0.002 + (0 if self.primary else 0.13))
            )
            item = dict(
                backend_frame_id=f"{i:06d}",
                input_evidence_hash=frame.evidence_hash,
                camera_from_object=returned,
            )
            if returned is not None:
                self.history.append(item)
            gauge = {"owner": "primary" if self.primary else "alternate"}
            return dict(
                **item,
                tracking_gauge_reference=gauge,
                output_index=i,
                retained_pose_snapshot=dict(
                    observations=self.history.copy(), tracking_gauge_reference=gauge
                ),
            )

        def close(self):
            self.closed = True

    primary, alternate = Worker(True), Worker(False)
    stream = InitializationFallbackBackend(
        primary, lambda: alternate, measured_handoff=True
    )
    for i in range(10):
        # Frame three resets the first attempt. Five subsequent observations certify the handoff.
        frame = SimpleNamespace(
            evidence_hash=str(i),
            mask=np.ones((8, 8), bool),
            depth_mm=np.full((8, 8), 0 if i == 3 else 500),
            intrinsics=np.eye(3),
        )
        row = stream.track_registered(frame)
        assert row["tracking_gauge_reference"] == {"owner": "alternate"}
        assert (
            row["retained_pose_snapshot"]["tracking_gauge_reference"]
            == row["tracking_gauge_reference"]
        )
        for entry in row["retained_pose_snapshot"]["observations"]:
            j = int(entry["backend_frame_id"])
            np.testing.assert_allclose(
                entry["camera_from_object"], pose(j * 0.002 + 0.13), atol=1e-15
            )
        if i < 9:
            assert "initialization_handoff" not in row
        else:
            assert row["camera_from_object"] is None
            assert [
                w["input_hash"] for w in row["initialization_handoff"]["observations"]
            ] == list("45678")
            assert row["retained_pose_snapshot"]["retired_backend_frame_ids"] == [
                "000000"
            ]
    assert alternate.calls == 9
    assert alternate.closed
    stream.close()
    assert primary.closed
