from types import SimpleNamespace

import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking.pinned_bundletrack_runner import (
    NonInteractivePdbGuard,
    PinnedBundleTrackRuntime,
    PinnedBundleTrackSession,
    _has_initial_native_depth_support,
    open_pinned_bundletrack_runtime,
)


def _registered_frame(
    *,
    index: int,
    depth_mm: np.ndarray,
    mask: np.ndarray,
    rgb: np.ndarray | None = None,
) -> RegisteredBundleTrackInput:
    shape = depth_mm.shape
    color = (
        np.full((*shape, 3), 120, dtype=np.uint8)
        if rgb is None
        else rgb
    )
    k = np.array([[500.0, 0.0, shape[1] / 2.0], [0.0, 500.0, shape[0] / 2.0], [0.0, 0.0, 1.0]])
    ts = 1_000_000_000 + index * 33_333_333
    return RegisteredBundleTrackInput(
        ("test", "seq", "cam", "epoch", "color", "rgbd", "obj"),
        ts,
        ts,
        color,
        depth_mm,
        mask,
        k,
        f"frame-{index:06d}",
    )


def _valid_depth_and_mask(shape=(64, 64), base_mm=1200):
    yy, xx = np.indices(shape)
    mask = (yy >= 12) & (yy < 48) & (xx >= 12) & (xx < 48)
    depth = np.zeros(shape, dtype=np.uint16)
    # Gentle depth ramp so 95th-percentile trimming keeps interior pixels.
    depth[mask] = (base_mm + (yy[mask] - 12)).astype(np.uint16)
    return depth, mask


def test_initial_native_depth_support_checks_zfar_mask_and_erosion():
    depth_mm, mask = _valid_depth_and_mask(base_mm=1200)
    mask_u8 = (mask.astype(np.uint8)) * np.uint8(255)
    depth_m = depth_mm.astype(np.float32) * np.float32(0.001)

    assert not _has_initial_native_depth_support(depth_m, mask_u8, zfar_m=1.0)
    assert _has_initial_native_depth_support(depth_m, mask_u8, zfar_m=2.0)

    # Empty mask or tiny mask (<100 foreground pixels) must be deferred.
    assert not _has_initial_native_depth_support(depth_m, np.zeros_like(mask_u8), zfar_m=2.0)
    tiny = np.zeros_like(mask_u8)
    tiny[20:28, 20:28] = 255
    assert not _has_initial_native_depth_support(depth_m, tiny, zfar_m=2.0)

    # Zero depth inside mask must be deferred.
    assert not _has_initial_native_depth_support(np.zeros_like(depth_m), mask_u8, zfar_m=2.0)

    # Uniform constant depth is wiped out by `depth[depth >= percentile(..., 95)] = 0`.
    constant_depth = np.where(mask, np.float32(0.65), np.float32(0.0))
    assert not _has_initial_native_depth_support(constant_depth, mask_u8, zfar_m=2.0, percentile=95.0)
    assert _has_initial_native_depth_support(constant_depth, mask_u8, zfar_m=2.0, percentile=100.0)

    # Isolated checkerboard spikes fail 3x3 depth-erosion support.
    isolated = np.zeros_like(depth_m)
    ys, xs = np.nonzero(mask)
    keep = ((ys % 2) == 0) & ((xs % 2) == 0)
    isolated[ys[keep], xs[keep]] = np.float32(0.70) + (ys[keep] * np.float32(0.002))
    assert not _has_initial_native_depth_support(isolated, mask_u8, zfar_m=2.0, erode_diff_m=0.001)


def test_runtime_defers_unobservable_initial_frames_and_initializes_on_first_supported():
    class _FakeFrameStatus:
        class Frame:
            FAIL = 0
            NO_BA = 1
            OTHER = 2

    class _FakeTracker:
        def __init__(self, fail_first_run: bool = False):
            self.cnt = -1
            self.calls: list[str] = []
            self.fail_first_run = fail_first_run
            self.p_nerf = None
            self.kf_to_nerf_list: list = []
            self.bundler = SimpleNamespace(_frames={}, _keyframes=[], _newframe=None)

        def run(self, color, depth, k, id_str, *, mask, occ_mask, pose_in_model):
            self.cnt += 1
            self.calls.append(id_str)
            if self.fail_first_run and len(self.calls) == 1:
                nf = SimpleNamespace(
                    _id=self.cnt,
                    _id_str=id_str,
                    _status=_FakeFrameStatus.Frame.FAIL,
                    _pose_in_model=np.eye(4),
                )
                self.bundler._newframe = nf
                return
            nf = SimpleNamespace(
                _id=self.cnt,
                _id_str=id_str,
                _status=_FakeFrameStatus.Frame.OTHER,
                _pose_in_model=np.eye(4),
            )
            self.bundler._frames[self.cnt] = nf
            if self.cnt == 0:
                self.bundler._keyframes.append(nf)
            self.bundler._newframe = nf

        def on_finish(self):
            pass

    tracker = _FakeTracker(fail_first_run=True)
    session = PinnedBundleTrackSession(tracker, erode_mask_size=3, depth_zfar_m=2.0)
    runtime = PinnedBundleTrackRuntime(
        session=session,
        tracking={"depth_processing": {"zfar": 2.0}},
        evidence={},
        frame_status=_FakeFrameStatus,
        debugger_guard=NonInteractivePdbGuard(),
    )
    depth_valid, mask_valid = _valid_depth_and_mask(base_mm=1200)

    # Frame 0: empty mask -> deferred cleanly without touching native tracker.run.
    r0 = runtime.track_registered(
        _registered_frame(index=0, depth_mm=depth_valid, mask=np.zeros_like(mask_valid))
    )
    assert r0["status"] == "not_observable"
    assert r0["reason"] == "insufficient_initial_mask_depth_support"
    assert r0["camera_from_object"] is None
    assert r0["retained_pose_snapshot"]["observations"] == []
    assert tracker.calls == []
    assert tracker.cnt == -1

    # Frame 1: zero depth inside mask -> also deferred cleanly.
    r1 = runtime.track_registered(
        _registered_frame(index=1, depth_mm=np.zeros_like(depth_valid), mask=mask_valid)
    )
    assert r1["status"] == "not_observable"
    assert r1["reason"] == "insufficient_initial_mask_depth_support"
    assert tracker.calls == []

    # Frame 2: valid >1.0 m depth under zfar=2.0 -> native tracker runs, fails once,
    # leaving bundler._frames empty; runner resets cnt=-1 so next frame still inits at id 0.
    r2 = runtime.track_registered(
        _registered_frame(index=2, depth_mm=depth_valid, mask=mask_valid)
    )
    assert r2["status"] == "not_observable"
    assert r2["reason"] == "tracker_failed_current_observation"
    assert tracker.calls == ["000002"]
    assert tracker.cnt == -1

    # Frame 3: native tracker initializes cleanly with _id == 0 and id_str == "000003".
    r3 = runtime.track_registered(
        _registered_frame(index=3, depth_mm=depth_valid, mask=mask_valid)
    )
    assert r3["status"] == "candidate"
    assert r3["camera_from_object"] is not None
    assert tracker.calls == ["000002", "000003"]
    assert tracker.cnt == 0
    assert [row["backend_frame_id"] for row in r3["retained_pose_snapshot"]["observations"]] == ["000003"]
    runtime.close()


def test_open_pinned_bundletrack_runtime_rejects_invalid_depth_zfar(tmp_path):
    dummy = tmp_path / "missing"
    for bad in (True, 0.0, 0.1, 25.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="depth_zfar_m"):
            open_pinned_bundletrack_runtime(
                output_root=tmp_path / "out",
                source_root=dummy,
                build_root=dummy,
                dependency_prefix=dummy,
                checkpoint_path=dummy,
                depth_zfar_m=bad,
            )
