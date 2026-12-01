from types import SimpleNamespace

import numpy as np
import pytest


def test_sparse_lookup_preserves_native_depth_mask_and_color():
    cp = pytest.importorskip("cupy")
    from evidencescene.tracking._multiview_cuda import cuda_available

    if not cuda_available():
        pytest.skip("CUDA unavailable")
    from evidencescene.tracking._sparse_measured_surface import SparseSurface

    h, w = 64, 80
    y, x = np.indices((h, w))
    bits = (x + y) % 2 == 0
    depth = np.where(bits, 700 + x % 7, 0).astype(np.uint16)
    mask = (x >= 8) & (x <= 70) & (y >= 8) & (y <= 55)
    rgb = np.stack((x, y, (x + y) % 255), axis=-1).astype(np.uint8)
    depth[25:38, 32:45] = 0
    frame = SimpleNamespace(
        color_rgb=rgb,
        depth_mm=depth,
        mask=mask,
        intrinsics=np.array([[100.0, 0, 40], [0, 100.0, 32], [0, 0, 1]]),
    )
    s = SparseSurface(frame)
    assert s.ready
    native_z, colors, membership, low = (
        cp.asnumpy(v) for v in (s.depth, s.color, s.mask, s.low)
    )
    assert low[31, 38] == 0 and native_z[31, 38] == 0
    good = low > 0
    ax, ay = colors[:, :, 0][good], colors[:, :, 1][good]
    assert np.all(np.hypot(x[good] - ax, y[good] - ay) <= 2)
    np.testing.assert_array_equal(native_z[good], depth[ay, ax])
    np.testing.assert_array_equal(membership[good], mask[ay, ax])


def test_camera_path_needs_a_published_surface_and_has_bounded_history(monkeypatch):
    pytest.importorskip("cupy")
    from evidencescene.tracking import _camera_surface_reentry as m

    s = m.CameraSurfaceReentry()
    class HostSamples(np.ndarray):
        def get(self):
            return np.asarray(self)
    samples = np.array([[0.,0.,.7]]).view(HostSamples)
    monkeypatch.setattr(
        m.CameraObservation,
        "surface",
        property(lambda self: SimpleNamespace(ready=True,samples=[samples])),
    )
    monkeypatch.setattr(
        m.CameraObservation, "alternatives", property(lambda self: np.eye(4)[None])
    )
    shift = np.eye(4)
    shift[0, 3] = 0.001
    monkeypatch.setattr(
        m.CameraObservation,
        "motion_from",
        lambda self, other, get_model: (
            shift,
            dict(method="synthetic", background_validation_inliers=100),
        ),
    )
    witnessed = False
    monkeypatch.setattr(
        m,
        "compare_surface_motion",
        lambda *args: {"fit": {}, "validation": {}} if witnessed else None,
    )
    pose = np.eye(4)
    for i in range(72):
        frame = SimpleNamespace(evidence_hash=f"ordinary{i}")
        assert s.update(frame, i, pose, None)[0] is None
    assert len(s.surfaces) == 8 and len(s.recent) == 8
    link, edge = s.update(SimpleNamespace(evidence_hash="missing72"), 72, None, None)
    assert (
        link is None
        and edge["local"]["length"] == 1
        and edge["local"]["source_frame_index"] < 72
    )
    assert not s.recent[-1].published_anchor
    witnessed = True
    link, edge = s.update(SimpleNamespace(evidence_hash="missing73"), 73, None, None)
    assert link[1]["path_sha256"] in [r["path_sha256"] for r in edge["paths"]]
    assert link[1]["source_frame_index"] < 72 and not s.recent[-1].published_anchor
    s.clear()
    assert s.update(SimpleNamespace(evidence_hash="missing74"), 74, None, None) == (
        None,
        None,
    )


def test_correction_requires_two_spaced_supporting_surfaces_and_pose_agreement(monkeypatch):
    cp = pytest.importorskip("cupy")
    from evidencescene.tracking._multiview_cuda import cuda_available
    from evidencescene.tracking import _camera_surface_reentry as m
    if not cuda_available():
        pytest.skip("CUDA unavailable")
    def translated(dx):
        p=np.eye(4)
        p[0,3]=dx
        return p
    def observation(i):
        return m.CameraObservation(SimpleNamespace(evidence_hash=f"h{i}"),i,np.eye(4))
    latest=observation(20)
    latest.pose=translated(.050)
    latest.surface=SimpleNamespace(samples=[cp.asarray([[0.,0.,.7]])])
    state=m.CameraSurfaceReentry()
    def add(i,dx):
        src=observation(i)
        src.surface=object()
        src.alternatives=np.repeat(np.eye(4)[None],22,axis=0)
        state.surfaces.append(src)
        latest.paths[i]=m.CameraPath(translated(dx),1.,1,f"path{i}")
    def verify(a,b,motion,rivals):
        assert rivals.shape==(23,4,4)
        np.testing.assert_allclose(motion @ rivals[-1],latest.pose)
        return {k:dict(score=.9,rival_margin=.2) for k in ("fit","validation")}
    monkeypatch.setattr(m,"compare_surface_motion",verify)
    add(0,.004)
    assert state.challenge_primary(latest) is None
    add(6,.005)
    assert state.challenge_primary(latest) is None
    add(15,.1)
    assert state.challenge_primary(latest) is None
    add(16,.006)
    assert state.challenge_primary(latest) is None
    state.surfaces[-1].gauge_proof = dict(method="measured_surface_link_to_initial_gauge")
    pose, evidence=state.challenge_primary(latest)
    np.testing.assert_allclose(pose,translated(.006))
    assert [w["source_frame_index"] for w in evidence["witnesses"]]==[16,0]
    assert evidence["witness_center_distance_m"] < .01


def test_gauge_witness_does_not_restart_after_shared_drift(monkeypatch):
    cp=pytest.importorskip("cupy")
    from evidencescene.tracking._multiview_cuda import cuda_available
    from evidencescene.tracking import _camera_surface_reentry as m
    if not cuda_available():
        pytest.skip("CUDA unavailable")
    def anchor(i,offset):
        pose=np.eye(4)
        pose[0,3]=offset
        obs=m.CameraObservation(SimpleNamespace(evidence_hash=str(i)),i,pose)
        obs.surface=SimpleNamespace(samples=[cp.asarray([[.03,0,.8]])])
        obs.alternatives=np.eye(4)[None]
        return obs
    state=m.CameraSurfaceReentry()
    seed=anchor(0,0.)
    state.observe_primary(seed.frame, 0, seed.pose)
    assert state.certify_source(seed,None)["seed"]==0
    state.observe_primary(seed.frame, 1, None)
    state.clear()
    later=anchor(64,.075)
    monkeypatch.setattr(m.CameraObservation,"motion_from",lambda *args:(np.eye(4),{"verified":True}))
    monkeypatch.setattr(m,"compare_surface_motion",lambda *args:dict(fit={},validation={}))
    assert state.certify_source(later,None) is None
    linked=anchor(72,.004)
    assert state.certify_source(linked,None)["seed_hash"]=="0"
    monkeypatch.setattr(m,"compare_surface_motion",lambda *args:None)
    assert state.certify_source(linked,None) is None


def test_first_surface_after_an_abstention_cannot_redefine_the_published_gauge():
    from evidencescene.tracking._camera_surface_reentry import CameraSurfaceReentry

    state = CameraSurfaceReentry()
    initial = SimpleNamespace(evidence_hash="initial")
    resumed = SimpleNamespace(index=16, frame=SimpleNamespace(evidence_hash="resumed"))
    state.observe_primary(initial, 0, None)
    state.observe_primary(initial, 3, np.eye(4))
    state.observe_primary(initial, 4, None)
    state.clear()
    state.observe_primary(resumed.frame, 16, np.eye(4))
    assert state.certify_source(resumed, None) is None

    uninterrupted = CameraSurfaceReentry()
    uninterrupted.observe_primary(initial, 0, None)
    uninterrupted.observe_primary(initial, 12, np.eye(4))
    uninterrupted.observe_primary(resumed.frame, 16, np.eye(4))
    proof = uninterrupted.certify_source(resumed, None)
    assert (proof["published_gauge_frame"], proof["published_gauge_hash"]) == (12, "initial")


def test_measured_ordinary_pose_skips_only_between_camera_checkpoints(monkeypatch):
    pytest.importorskip("cupy")
    from evidencescene.tracking import _camera_surface_reentry as m

    state = m.CameraSurfaceReentry()
    frame = SimpleNamespace(evidence_hash="target")
    seed = m.CameraObservation(SimpleNamespace(evidence_hash="origin"), 0, np.eye(4))
    seed.paths[0] = m.CameraPath(np.eye(4), 0., 0, "origin")
    monkeypatch.setattr(m.CameraObservation, "surface", property(lambda self: SimpleNamespace(ready=True)))
    monkeypatch.setattr(m.CameraObservation, "alternatives", property(lambda self: np.eye(4)[None]))
    monkeypatch.setattr(m, "compare_surface_motion", lambda *args: dict(fit={}, validation={}))
    calls = []
    def camera(current, previous, get_model):
        calls.append((current.index, previous.index))
        return None
    monkeypatch.setattr(m.CameraObservation, "motion_from", camera)
    state.gauge_seed = seed
    state.surfaces.append(seed)
    state.recent.append(seed)
    link, edge = state.update(frame, 1, np.eye(4), None)
    assert link is None and edge["ordinary_pose_surface_check"]["source_hash"] == "origin"
    assert not calls
    state.update(frame, 2, None, None)
    assert (2, 1) in calls
    state.update(frame, 8, np.eye(4), None)
    assert (8, 0) in calls
