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
def test_camera_local_pose_is_invariant_to_recording_and_object_ids(device):
    import cv2

    from evidencescene.tracking._multiview_cuda import cuda_available

    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")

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


def test_native_rgbd_micro_jitter_gate_rejects_degraded_crop_perturbation():
    import cv2
    from evidencescene.tracking._multiview_registration import (
        PatchKeyframes,
        rebase_dense,
        samples,
    )

    rng = np.random.default_rng(314)
    h, w = 96, 128
    gray = cv2.GaussianBlur(rng.integers(20, 235, (h, w), dtype=np.uint8), (5, 5), 1.1)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[18:78, 24:104] = 1
    yy, xx = np.indices((h, w))
    depth = 0.62 + 0.0003 * (xx - 64) - 0.0002 * (yy - 48)
    k = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 48.0], [0.0, 0.0, 1.0]])

    exact_pose = np.eye(4)
    nat_dense = samples(gray, mask, depth, k, exact_pose)
    assert nat_dense[1].shape == (len(nat_dense[0]), 4)
    jitter_pose = np.eye(4)
    jitter_pose[:3, 3] = [0.0025, -0.0020, 0.0025]

    s_exact = PatchKeyframes._native_rgbd_score(exact_pose, nat_dense, gray, mask, depth, k)
    s_jitter = PatchKeyframes._native_rgbd_score(jitter_pose, nat_dense, gray, mask, depth, k)
    assert s_exact > 100.0
    assert s_jitter < 0.985 * s_exact

    # Verify rebasing native dense samples preserves (N, 4) aux and score invariance
    rot_corr = np.eye(4)
    rot_corr[:3, :3] = cv2.Rodrigues(np.array([0.02, -0.015, 0.01]))[0]
    rot_corr[:3, 3] = [0.004, -0.003, 0.002]
    rebased_nat = rebase_dense(nat_dense, rot_corr)
    assert rebased_nat[1].shape == nat_dense[1].shape
    eval_mask = np.zeros((h, w), dtype=np.uint8)
    eval_mask[16:80, 22:106] = 1
    s_orig_eval = PatchKeyframes._native_rgbd_score(
        exact_pose, nat_dense, gray, eval_mask, depth, k
    )
    s_rebased = PatchKeyframes._native_rgbd_score(
        exact_pose @ np.linalg.inv(rot_corr), rebased_nat, gray, eval_mask, depth, k
    )
    assert abs(s_rebased - s_orig_eval) < 1e-6

    # Verify PatchKeyframes preserves native resolution and blocks a degraded 3 mm crop reloc jitter on %8==0
    tracker = PatchKeyframes()
    tracker.frame_index = 1
    assert tracker.track_observation(gray, mask, depth, k) is not None
    for _ in range(6):
        tracker.frame_index += 1
        assert tracker.track_observation(gray, mask, depth, k) is not None
    # Simulate an EdgeKeyframes pose update on bank[0] so _native_bank rebasing is also exercised
    old_b0 = tracker.bank[0]
    tiny_shift = np.eye(4)
    tiny_shift[:3, 3] = [1e-5, -1e-5, 0.0]
    tracker.bank[0] = (
        *old_b0[:4],
        tiny_shift,
        rebase_dense(old_b0[5], np.linalg.inv(tiny_shift) @ old_b0[4]),
        old_b0[6],
    )
    tracker.recent_match = None
    # On frame_index == 8 (% 8 == 0), force pair+crop refine to propose jitter_pose (+2.5 mm crop bias)
    tracker.frame_index = 8
    orig_pair = tracker.pair
    orig_refine = tracker.refine
    tracker.pair = lambda view, obs: (jitter_pose.copy(), 40)
    tracker.refine = (
        lambda pose_in, views, g, m, d, intr, **kw: jitter_pose.copy()
        if g.shape == (176, 176)
        else orig_refine(pose_in, views, g, m, d, intr, **kw)
    )
    out_pose = tracker.track_observation(gray, mask, depth, k)
    tracker.pair = orig_pair
    tracker.refine = orig_refine
    assert out_pose is not None
    assert np.linalg.norm(out_pose[:3, 3]) < 5e-4
    assert tracker._native_bank[1][0] is tiny_shift
    assert tracker._native_bank[1][1][1].shape[1] == 4
    assert len(tracker._native_bank) <= 52


def test_reentry_provenance_follows_longest_gap_until_origin_pose_matches(monkeypatch):
    backend = MultiviewRgbdBackend(device="cpu")
    frame = RegisteredBundleTrackInput(
        ("lab", "test", "cam", "epoch", "color", "rgbd", "item"), 1, 1,
        np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.uint16),
        np.ones((8, 8), bool), np.eye(3), "gap-test",
    )
    controller = backend._grasp_controller
    pose = np.eye(4)
    other = pose.copy()
    other[0, 3] = 0.1
    missing = {0, 2, 3, 6, 8, 9, 10}

    def step(*args):
        i = backend._index
        if i == 12:
            controller.reference_checked_pose = other
        if i == 13:
            controller.reference_checked_pose = pose.copy()
        return None if i in missing else pose.copy()

    monkeypatch.setattr(controller, "step_rgbd", step)
    monkeypatch.setattr(controller, "is_frame_camera_static", lambda f: True)
    hashes = []
    try:
        for i in range(15):
            current = replace(frame, color_timestamp_ns=i+1, depth_timestamp_ns=i+1)
            row = backend.track_registered(current)
            hashes.append(current.evidence_hash)
            if i in missing or i < 4 or i >= 13:
                assert "reentry_evidence" not in row
                continue
            left, right = (1, 4) if i < 11 else (7, 11)
            expected = dict(
                last_frame_before_gap=f"{left:06d}", last_input_hash_before_gap=hashes[left],
                first_frame_after_gap=f"{right:06d}", first_input_hash_after_gap=hashes[right],
                unissued_observations=right-left-1,
            )
            assert row["reentry_evidence"] == expected
            row["reentry_evidence"].clear()
            retained = row["retained_pose_snapshot"]["observations"][-1]
            assert retained["reentry_evidence"] == expected
            retained["reentry_evidence"].clear()
    finally:
        backend.close()
