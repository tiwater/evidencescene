from dataclasses import replace

import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.surface.causal_object_surface import CausalObjectSurface
from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend


def test_registered_candidate_history_failure_and_stream_identity():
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
    backend, surface = MultiviewRgbdBackend(), CausalObjectSurface()
    for i in range(4):
        frame = replace(
            first,
            color_timestamp_ns=i + 1,
            depth_timestamp_ns=i + 1,
            mask=np.zeros_like(first.mask) if i == 2 else first.mask,
        )
        out = backend.track_registered(frame)
        assert out["status"] == ("not_observable" if i == 2 else "candidate")
        assert out["input_evidence_hash"] == frame.evidence_hash
        assert not out["world_pose_authorized"]
        surface.update(frame, out)
    with pytest.raises(ValueError, match="timestamps"):
        backend.track_registered(frame)
    with pytest.raises(ValueError, match="stream"):
        backend.track_registered(
            replace(first, stream_key=(*first.stream_key[:-1], "other"))
        )
    backend.close()
    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.track_registered(frame)
