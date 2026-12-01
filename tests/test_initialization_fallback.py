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
