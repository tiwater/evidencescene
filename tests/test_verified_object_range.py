from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking._verified_object_range import VerifiedObjectRange


def registered(depth):
    h, w = depth.shape
    rgb = np.random.default_rng(412).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return RegisteredBundleTrackInput(
        ("set", "clip", "cam", "epoch", "color", "rgbd", "object"),
        1,
        1,
        rgb,
        depth,
        np.ones(depth.shape, bool),
        np.array([[320.0, 0.0, w / 2], [0.0, 320.0, h / 2], [0.0, 0.0, 1.0]]),
        "source",
    )


def test_raw_evidence_remains_bound_when_distant_ranges_are_rejected():
    grid = np.full((64, 80), 600, np.uint16)
    frame = registered(grid)
    backend = MultiviewRgbdBackend(device="cpu", edge_refinement=False)
    backend._range_filter = VerifiedObjectRange()
    try:
        for i in range(3):
            row = backend.track_registered(
                replace(frame, depth_timestamp_ns=i + 1, color_timestamp_ns=i + 1)
            )
            assert "range_rejection_evidence" not in row
        far = grid.copy()
        far[:, 50:] = 1100
        fourth = replace(
            frame, depth_mm=far, depth_timestamp_ns=4, color_timestamp_ns=4
        )
        observed = []
        backend._witness = SimpleNamespace(check=lambda f, *args: observed.append(f))
        row = backend.track_registered(fourth)
        assert observed == [fourth]
        backend._witness = None
        evidence = row["range_rejection_evidence"]
        filtered = far.copy()
        filtered[:, 50:] = 0
        expected = replace(
            fourth, depth_mm=filtered, source_evidence_hash=fourth.evidence_hash
        )
        assert evidence["excluded_readings"] == 30 * 64
        assert (
            row["input_evidence_hash"]
            == evidence["registered_evidence_hash"]
            == fourth.evidence_hash
        )
        assert evidence["filtered_evidence_hash"] == expected.evidence_hash
        assert expected.evidence_hash != fourth.evidence_hash
        assert np.array_equal(fourth.depth_mm, far)
    finally:
        backend.close()


def test_farther_stationary_surface_is_protected_when_new_occluder_is_nearer():
    grid = np.full((64, 80), 800, np.uint16)
    frame = registered(grid)
    state = VerifiedObjectRange()
    for i in range(3):
        assert state.exclude(frame, i)[1] is None
    occluded = grid.copy()
    occluded[:, :40] = 590
    f = replace(frame, depth_mm=occluded)
    assert state.exclude(f, 3)[0] is f.depth_mm
