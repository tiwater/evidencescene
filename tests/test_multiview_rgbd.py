from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.surface.causal_object_surface import CausalObjectSurface
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking.object_centric_observation_session import (
    ObjectCentricObservationSession,
)


@pytest.mark.parametrize("edges", [False, True])
def test_registered_candidate_history_failure_and_stream_identity(edges):
    image = np.random.default_rng(81).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    first = RegisteredBundleTrackInput(
        ("dataset", "session", "cam", "epoch", "color", "rgbd", "item"),
        1,
        1,
        image,
        np.full(image.shape[:2], 600, np.uint16),
        np.ones(image.shape[:2], bool),
        np.array([[80.0, 0, 32], [0, 80.0, 24], [0, 0, 1]]),
        "synthetic",
    )
    backend, surface = (
        MultiviewRgbdBackend(edge_refinement=edges, verify_pose=True),
        CausalObjectSurface(),
    )
    masks = SimpleNamespace(
        advance=lambda frame, initialize=False: frame,
        close=lambda: None,
        last_diagnostic={},
    )
    session = ObjectCentricObservationSession(
        masks=masks, poses=backend, surface=surface
    )
    with pytest.raises(ValueError, match="grid"):
        backend.track_registered(replace(first, mask=first.mask[1:]))
    for i in range(12):
        frame = replace(
            first,
            color_timestamp_ns=i + 1,
            depth_timestamp_ns=i + 1,
            mask=np.zeros_like(first.mask) if i == 2 else first.mask,
        )
        out = session.advance(frame, initialize=i == 0)
        assert out["status"] == ("not_observable" if i == 2 else "candidate")
        assert out["input_evidence_hash"] == frame.evidence_hash
        assert not out["world_pose_authorized"]
        assert out["pose_source"] == "multiview_rgbd"
        check = out["appearance_depth_check"]
        assert check["status"] == (
            "initialized" if i == 0 else "unsupported" if i == 2 else "supported"
        )
        if i not in (0, 2):
            assert check["anchor"]["output_index"] == 0
            assert check["anchor"]["input_evidence_hash"] == first.evidence_hash
        assert "surface_evidence" in out
    with pytest.raises(ValueError, match="timestamps"):
        backend.track_registered(frame)
    with pytest.raises(ValueError, match="stream"):
        backend.track_registered(
            replace(first, stream_key=(*first.stream_key[:-1], "other"))
        )
    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.track_registered(frame)


def test_observation_session_default_backend_tracks_registered_frame():
    from evidencescene.tracking._multiview_edges import EdgeKeyframes
    from evidencescene.tracking._multiview_cuda import cuda_available

    masks = SimpleNamespace(
        advance=lambda frame, initialize=False: frame, close=lambda: None, last_diagnostic={}
    )
    frame = RegisteredBundleTrackInput(
        ("dataset", "test", "cam", "epoch", "color", "rgbd", "object"), 1, 1,
        np.random.default_rng(5).integers(0, 256, (48, 64, 3), dtype=np.uint8),
        np.full((48, 64), 600, np.uint16), np.ones((48, 64), bool),
        np.array([[80.0, 0, 32], [0, 80.0, 24], [0, 0, 1]]), "default",
    )
    session = ObjectCentricObservationSession(masks=masks)
    try:
        assert isinstance(session.poses._tracker, EdgeKeyframes)
        observation = session.advance(frame, initialize=True)
        assert observation["status"] == "candidate"
        assert observation["pose_source"] == "multiview_rgbd"
        assert observation["registration_device"] == ("cuda" if cuda_available() else "cpu")
    finally:
        session.close()
