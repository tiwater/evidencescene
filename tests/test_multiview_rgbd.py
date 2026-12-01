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


@pytest.mark.parametrize("corner", [(0, 0), (32, 13), (69, 46)])
def test_depth_conditioning_crop_preserves_holes_and_sensor_borders(corner):
    from evidencescene.tracking._multiview_registration import supported_depth
    import cv2

    x, y = corner
    mask = np.zeros((70, 93), np.uint8)
    mask[y:y+24, x:x+24] = 1
    mask[y+10:y+12, x+10:x+12] = 0
    depth = np.full(mask.shape, .62, dtype=np.float64)
    depth[y+7, x+8] = 0
    depth[y+10:y+12, x+10:x+12] = 1.3
    original = depth.copy()
    support, corrected = supported_depth(mask[:, ::-1], depth[:, ::-1])
    expected = cv2.erode(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)),
                         np.ones((5, 5), np.uint8))
    np.testing.assert_array_equal(support[:, ::-1], expected)
    original[y+7, x+8] = .62
    original[y+10:y+12, x+10:x+12] = .62
    np.testing.assert_allclose(corrected[:, ::-1], original, rtol=0, atol=2e-14)
    assert depth[y+7, x+8] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_camera_local_pose_is_invariant_to_recording_and_object_ids(device, monkeypatch):
    import cv2

    from evidencescene.tracking._multiview_cuda import cuda_available

    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")

    # This case expects a depth-free first observation to abstain.
    monkeypatch.delenv("EVIDENCESCENE_BOOTSTRAP_MODEL", raising=False)
    rgb = np.random.default_rng(76).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 650, dtype=np.uint16)
    k = np.array([[100., 0., 32.], [0., 100., 24.], [0., 0., 1.]])
    tracks = []
    for recording, target, clock in (("sugar_box_yalehand0", "sugar", 10), ("unknown-stream", "unlabeled", 900)):
        cv2.setRNGSeed(0)
        backend = MultiviewRgbdBackend(device=device)
        rows = []
        try:
            for i in range(10):
                frame = RegisteredBundleTrackInput(
                    ("dataset", recording, "cam", "epoch", "color", "rgbd", target),
                    clock * (i+1), clock * (i+1), np.roll(rgb, i, axis=1),
                    depth if i else np.zeros_like(depth),
                    np.ones(depth.shape, bool), k, f"{recording}-{target}-{i}",
                )
                result = backend.track_registered(frame)
                assert result["stream_key"][6] == target
                rows.append((result["status"], result["camera_from_object"]))
        finally:
            backend.close()
        tracks.append(rows)
    assert tracks[0] == tracks[1]
    assert tracks[0][0] == ("not_observable", None)
    assert tracks[0][-1][1] is not None


def test_delayed_gauge_reference_remains_bound_to_first_successful_frame():
    rgb = np.random.default_rng(52).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 600, dtype=np.uint16)
    first = RegisteredBundleTrackInput(
        ("lab", "session", "cam", "epoch", "color", "rgbd", "item"),
        100, 103, rgb, np.zeros_like(depth), np.ones(depth.shape, bool),
        np.array([[80., 0., 32.], [0., 80., 24.], [0., 0., 1.]]), "no-depth",
    )
    backend = MultiviewRgbdBackend(device="cpu")
    try:
        pending = backend.track_registered(first)
        assert pending["camera_from_object"] is None
        assert pending["tracking_gauge_reference"] is None
        valid = replace(first, depth_mm=depth, color_timestamp_ns=200, depth_timestamp_ns=203)
        initialized = backend.track_registered(valid)
        expected = dict(backend_frame_id="000001", color_timestamp_ns="200",
                        depth_timestamp_ns="203", input_evidence_hash=valid.evidence_hash)
        assert initialized["tracking_gauge_reference"] == expected
        np.testing.assert_allclose(initialized["camera_from_object"], np.eye(4))
        initialized["tracking_gauge_reference"]["backend_frame_id"] = "modified"
        for i, raw in enumerate((first, valid), start=3):
            result = backend.track_registered(replace(raw, color_timestamp_ns=100*i, depth_timestamp_ns=100*i+3))
            assert result["tracking_gauge_reference"] == expected
            assert result["retained_pose_snapshot"]["tracking_gauge_reference"] == expected
    finally:
        backend.close()


@pytest.mark.parametrize("repeated_texture", [False, True])
def test_masked_corner_scan_matches_whole_frame(repeated_texture):
    import cv2
    from evidencescene.tracking._multiview_registration import masked_corners

    rng = np.random.default_rng(751)
    for _ in range(50):
        height, width = rng.integers(10, 250, size=2)
        if repeated_texture:
            image = ((np.indices((height, width)).sum(axis=0) // 5 % 2) * 200).astype(np.uint8)
        else:
            image = rng.integers(0, 256, (height, width), dtype=np.uint8)
        x, y = rng.integers(width), rng.integers(height)
        mask = np.zeros_like(image)
        mask[y:y+71, x:x+65] = 1
        baseline = cv2.goodFeaturesToTrack(image, 200, 0.004, 4, mask=mask)
        np.testing.assert_array_equal(masked_corners(image, mask), baseline)


def test_lk_bottom_right_crop_matches_full_frame_optical_flow():
    import cv2
    from evidencescene.tracking._multiview_registration import _lk_crop_extent

    rng = np.random.default_rng(1337)
    prev = rng.integers(0, 256, (320, 480), dtype=np.uint8)
    curr = np.roll(prev, (2, -3), axis=(0, 1))
    mask = np.zeros_like(prev)
    mask[40:140, 60:180] = 1
    corners = cv2.goodFeaturesToTrack(prev, 80, 0.004, 4, mask=mask)
    assert corners is not None and len(corners) >= 20
    src = corners[:, 0].astype(np.float32)
    guess = (src + np.array([[-3.0, 2.0]], dtype=np.float32)).astype(np.float32)
    x1, y1 = _lk_crop_extent(prev.shape, src, guess, mask_bounds=cv2.boundingRect(mask))
    assert x1 < prev.shape[1] and y1 < prev.shape[0]
    opts = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    full_dst, full_fwd, _ = cv2.calcOpticalFlowPyrLK(prev, curr, src, guess.copy(), **opts)
    crop_dst, crop_fwd, _ = cv2.calcOpticalFlowPyrLK(
        np.ascontiguousarray(prev[:y1, :x1]),
        np.ascontiguousarray(curr[:y1, :x1]),
        src,
        guess.copy(),
        **opts,
    )
    np.testing.assert_array_equal(crop_fwd, full_fwd)
    np.testing.assert_array_equal(crop_dst, full_dst)


def test_backend_pose_rows_are_isolated_from_caller_mutation():
    rgb = np.random.default_rng(19).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 600, dtype=np.uint16)
    mask = np.ones((48, 64), bool)
    k = np.array([[80.0, 0.0, 32.0], [0.0, 80.0, 24.0], [0.0, 0.0, 1.0]])
    backend = MultiviewRgbdBackend(device="cpu")
    try:
        first = RegisteredBundleTrackInput(
            ("lab", "s", "cam", "e", "color", "rgbd", "obj"), 1, 1, rgb, depth, mask, k, "m0"
        )
        out0 = backend.track_registered(first)
        expected_pose = [list(r) for r in out0["camera_from_object"]]
        out0["camera_from_object"][0][3] = 999.0
        out0["retained_pose_snapshot"]["observations"][0]["camera_from_object"][1][3] = -999.0
        second = replace(first, color_timestamp_ns=2, depth_timestamp_ns=2)
        out1 = backend.track_registered(second)
        assert out1["retained_pose_snapshot"]["observations"][0]["camera_from_object"] == expected_pose
    finally:
        backend.close()


def test_verified_middle_view_has_its_original_identity_and_keeps_current_pose():
    from evidencescene.tracking._multiview_cuda import cuda_available

    if not cuda_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(16)
    rgb = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[12:-12, 20:-20] = True
    frame = RegisteredBundleTrackInput(("d", "s", "c", "e", "color", "rgbd", "o"),
                                       10, 10, rgb, np.full(mask.shape, 810, np.uint16), mask,
                                       np.array([[170.,0,64],[0,170.,48],[0,0,1]]), "middle")
    sdk = MultiviewRgbdBackend(device="cuda")
    try:
        target = sdk._new_measured_tracker()
        target.frame_index = 6
        target.update_rgbd(frame.color_rgb, frame.depth_mm, frame.mask, frame.intrinsics)
        current = target.last
        old_pose = np.eye(4)
        old_pose[0,3] = .013
        earlier = SimpleNamespace(pose=old_pose, frame=frame, frame_index=4, view=None)
        first_size = len(target.views)
        sdk._retain_cycle_anchor(target, earlier)
        assert len(target.views) == first_size
        original_row = dict(input_evidence_hash=frame.evidence_hash, status="not_observable", camera_from_object=None)
        sdk._rows["000004"] = original_row.copy()
        sdk._retain_cycle_anchor(target, earlier)
        assert target.last is current and len(target.views) == first_size + 1
        assert sdk._ids[target.views[0]] == "000004"
        assert 4 in target.retained_anchor_indices()
        np.testing.assert_array_equal(target.views[0].pose, old_pose)
        np.testing.assert_array_equal(target.pose, np.eye(4))
        assert sdk._rows["000004"] == original_row
    finally:
        sdk.close()


def test_cycle_depth_requires_independent_flow_and_preserves_the_original_gauge(monkeypatch):
    from evidencescene.tracking import _foreground_flow_gauge, _multiview_registration

    depth = np.full((12, 16), 800, np.uint16)
    frame = SimpleNamespace(mask=np.ones_like(depth), depth_mm=depth,
                            color_rgb=np.zeros((*depth.shape, 3), np.uint8), intrinsics=np.eye(3))
    earlier_pose = np.eye(4)
    earlier_pose[:3, 3] = [.02, .01, .03]
    relative = np.eye(4)
    relative[:2, :2] = [[0, -1], [1, 0]]
    relative[2, 3] = .04
    earlier_crop = object()
    sdk = SimpleNamespace(
        _cycle_depth_anchor=(object(), earlier_crop, earlier_pose, 3),
        _tracker=SimpleNamespace(prepare_depth=lambda mask, mm: (mask, mm * .001), flow=object()),
        _motion_hypotheses=SimpleNamespace(get_flow_model=lambda: None),
    )
    monkeypatch.setattr(_multiview_registration, "register", lambda *args: relative)
    observations = []
    verdict = None

    def verify(target, current, earlier_from_current, get_model):
        assert target is earlier_crop and current is frame
        np.testing.assert_allclose(earlier_from_current, np.linalg.inv(relative))
        observations.append(True)
        return verdict

    monkeypatch.setattr(_foreground_flow_gauge, "flow_support", verify)
    assert MultiviewRgbdBackend._link_cycle_depth(sdk, frame) is None
    verdict = dict(source_hash="earlier", target_hash="current", checked_cells=16)
    pose, evidence = MultiviewRgbdBackend._link_cycle_depth(sdk, frame)
    np.testing.assert_allclose(pose, relative @ earlier_pose)
    assert evidence["source_frame_index"] == 3 and evidence["source_hash"] == "earlier"
    depth.fill(0)
    assert MultiviewRgbdBackend._link_cycle_depth(sdk, frame) is None
    assert len(observations) == 2
