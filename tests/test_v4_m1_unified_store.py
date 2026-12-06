"""M1 (Pillar 5) verification tests for EvidenceScene v4.0.0a1.

Verifies:
1. Schema v2 additive SpatialSnapshot compatibility + historical snapshot_at + reset.
2. SceneStore.commit_bundle single-revision atomicity (`revision + 1`), seamless
   `changes_since()` replay, atomic eviction, and zero-leak rollback on validation/gate errors.
3. Multi-camera / multi-entity single-revision commits in SpatialRelationEvaluator and
   total elimination of shadow state copies (`_entity_lifecycles`, `_lifecycles_by_cursor`,
   `_affordance_anchors`, `_station_xyyaw`).
4. Unified EvidenceSceneRuntime (`ingest_frames`, zero throwaway SpatialRelationEvaluator
   sidecars, shared-store evaluator bridge, bounded view window, coordinate/cursor honesty).
5. Concurrent reader/writer isolation (readers never observe torn intermediate multi-entity state).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
)
from evidencescene.spatial_runtime import (
    EntityObservationHint,
    EvidenceSceneRuntime,
    PlaneHint,
    RGBDFrameInput,
)
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    GeometryRef,
    MeasuredAffordanceAnchor,
    ObjectSurface,
    PoseBundleItem,
    PoseTangent,
    RevisionConflict,
    SceneCapacityError,
    SceneCursor,
    SceneStore,
    SemanticObservation,
    SurfaceBundleItem,
)
from evidencescene.surface.persistent_static_surface import (
    ObservationProvenance,
    PersistentSurfaceSnapshot,
)


def _sample_mesh(frame_id: str = "world", *, epoch: int = 0, version: int = 1) -> PersistentSurfaceSnapshot:
    return PersistentSurfaceSnapshot(
        ready=True,
        reason="measured",
        epoch=epoch,
        version=version,
        coordinate_frame=frame_id,
        vertices_m=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float64),
        colors_rgb_u8=np.full((3, 3), 120, dtype=np.uint8),
        triangles=np.array([[0, 1, 2]], dtype=np.int32),
        newest_contributing_timestamp_ns=100,
        oldest_contributing_timestamp_ns=100,
        contributing_observations=(ObservationProvenance("obs", 100, "cam", 3),),
    )


def _make_top_down_obs(
    camera_id: str,
    obs_id: str,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    *,
    cam_xyz: tuple[float, float, float] = (0.0, 0.0, 0.60),
    obs_ns: int = 100,
) -> CalibratedCameraObservation:
    h, w = 96, 96
    k = np.array([[180.0, 0.0, 48.0], [0.0, 180.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.full((h, w, 3), 175, dtype=np.uint8)
    depth = np.full((h, w), cam_xyz[2], dtype=np.float32)
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    for (x0, x1, y0, y1, _z0, z1), color in boxes:
        z_top = cam_xyz[2] - z1
        wx = cam_xyz[0] + (us - 48.0) * z_top / 180.0
        wy = cam_xyz[1] - (vs - 48.0) * z_top / 180.0
        mask = (wx >= x0) & (wx <= x1) & (wy >= y0) & (wy <= y1) & (z_top < depth)
        depth[mask] = float(z_top)
        rgb[mask] = np.asarray(color, dtype=np.uint8)
    return CalibratedCameraObservation(
        camera_id=camera_id,
        observation_id=obs_id,
        rgb=rgb,
        depth_m=depth,
        intrinsics_matrix=k,
        camera_position_m=cam_xyz,
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_clock_id="sim-clock",
        observation_ns=obs_ns,
        camera_role="static",
        camera_convention="opengl",
    )


def test_schema_v2_snapshot_and_additive_v1_compatibility() -> None:
    store = SceneStore("world")
    s0 = store.snapshot()
    assert s0.schema_version == 2
    assert s0.entity_lifecycles == {}
    assert s0.entity_states_3d == {}
    assert s0.relation_edges == ()
    assert s0.entity_tracks_4d == {}
    assert s0.clearance_field_ref is None
    assert s0.affordance_anchors == {}
    assert s0.vo_alignments == {}
    assert s0.station_xyyaw is None
    assert store.snapshot_at(s0.cursor) is s0

    # MappingProxyType immutability enforced on v2 mappings
    with pytest.raises(TypeError):
        s0.affordance_anchors["x"] = MeasuredAffordanceAnchor("x", None, "grasp", (0.0, 0.0, 0.0))  # type: ignore[index]

    anc = MeasuredAffordanceAnchor("mug:rim", "mug", "rim_grasp", (0.1, 0.2, 0.3), cursor=s0.cursor, metadata={"k": 1})
    s1 = store.publish_affordance_anchors(s0.cursor, {anc.anchor_id: anc})
    assert s1.schema_version == 2
    assert s1.cursor.revision == 1
    assert s1.affordance_anchors["mug:rim"] == anc
    assert store.snapshot_at(s0.cursor) is s0
    assert store.snapshot_at(s1.cursor) is s1
    assert s0.affordance_anchors == {}

    s_reset = store.reset(s1.cursor)
    assert s_reset.cursor.epoch == 1 and s_reset.cursor.revision == 0
    assert s_reset.affordance_anchors == {}
    assert s_reset.station_xyyaw is None
    assert store.snapshot_at(s1.cursor) is None
    assert store.snapshot_at(s_reset.cursor) is s_reset


def test_commit_bundle_single_revision_atomicity_and_rollback() -> None:
    store = SceneStore("world", max_history=2)
    s0 = store.snapshot()
    admitted = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    rejected = evaluate_schur_observability_gate(pose_jacobian_ax=np.zeros((6, 6)), candidate_pose_index=0)

    next_cur = SceneCursor(s0.cursor.scene_id, s0.cursor.epoch, s0.cursor.revision + 1)
    T_a = np.eye(4)
    T_a[:3, 3] = [0.1, 0.0, 0.05]
    T_b = np.eye(4)
    T_b[:3, 3] = [-0.1, 0.0, 0.05]
    surf_a = ObjectSurface.from_points("a", GeometryRef("f", 0, 1), ("obs1",), [[0.0, 0.0, 0.0]], [2])

    s1 = store.commit_bundle(
        s0.cursor,
        surfaces=[SurfaceBundleItem("tabletop", _sample_mesh("world", version=1), "clk")],
        poses=[
            PoseBundleItem("a", T_a, "world", admitted, "tracker", "obs1", "clk", 100, geometry=surf_a, tangent=PoseTangent("scene_from_entity", "right")),
            PoseBundleItem("b", T_b, "world", admitted, "tracker", "obs1", "clk", 100),
        ],
        semantic_views=[
            SemanticObservation("cam0", "obs1", "det", "v1", 32, 32, ()),
            SemanticObservation("cam1", "obs1", "det", "v1", 32, 32, ()),
        ],
        entity_lifecycles={
            "a": EntityLifecycleRecord("a", "in_fov_verified", (0.1, 0.0, 0.05), next_cur, fov_status="in_fov"),
            "b": EntityLifecycleRecord("b", "in_fov_verified", (-0.1, 0.0, 0.05), next_cur, fov_status="in_fov"),
        },
        entity_states_3d={"a": {"stub": "v2_state_a"}},
        relation_edges=[{"subject": "a", "relation": "supported_by", "object": "tabletop"}],
        clearance_field_ref=GeometryRef("clearance", 0, 1),
        affordance_anchors={"a:top": MeasuredAffordanceAnchor("a:top", "a", "grasp_top", (0.1, 0.0, 0.08), cursor=next_cur)},
        vo_alignments={"cam0": {"method": "known_extrinsics"}},
        station_xyyaw=(0.25, -0.10, 0.50),
    )

    # Single atomic revision increment!
    assert s1.cursor == next_cur
    assert s1.cursor.revision == 1
    assert set(s1.surfaces.keys()) == {"tabletop"}
    assert set(s1.entity_poses.keys()) == {"a", "b"}
    assert set(s1.semantic_views.keys()) == {"cam0", "cam1"}
    assert set(s1.entity_lifecycles.keys()) == {"a", "b"}
    assert set(s1.affordance_anchors.keys()) == {"a:top"}
    assert s1.clearance_field_ref == GeometryRef("clearance", 0, 1)
    assert s1.station_xyyaw == (0.25, -0.10, 0.50)

    # Seamless changes_since replay: all bundle items carry s1.cursor
    batch = store.changes_since(s0.cursor)
    assert batch.resnapshot_required is False
    assert batch.snapshot is s1
    assert all(ch.cursor == s1.cursor for ch in batch.changes)
    kinds_subjects = {(ch.kind, ch.subject_id) for ch in batch.changes}
    assert ("surface", "tabletop") in kinds_subjects
    assert ("entity_pose", "a") in kinds_subjects
    assert ("entity_pose", "b") in kinds_subjects
    assert ("semantic_view", "cam0") in kinds_subjects
    assert ("semantic_view", "cam1") in kinds_subjects
    assert ("entity_lifecycle", "a") in kinds_subjects
    assert ("entity_lifecycle", "b") in kinds_subjects
    assert ("affordance_anchor", "a:top") in kinds_subjects
    assert ("clearance_field", "clearance") in kinds_subjects

    # Atomic rollback: invalid second pose leaves head & history 100% untouched
    with pytest.raises(ValueError, match="rejected"):
        store.commit_bundle(
            s1.cursor,
            surfaces=[SurfaceBundleItem("tabletop", _sample_mesh("world", version=2), "clk")],
            poses=[
                PoseBundleItem("a", T_a, "world", admitted, "tracker", "obs2", "clk", 200),
                PoseBundleItem("bad", T_b, "world", rejected, "tracker", "obs2", "clk", 200),
            ],
        )
    assert store.snapshot() is s1
    assert store.changes_since(s1.cursor).changes == ()

    # Stale cursor rollback
    with pytest.raises(RevisionConflict):
        store.commit_bundle(s0.cursor, station_xyyaw=(1.0, 2.0, 0.0))

    # Atomic whole-revision eviction when exceeding max_history=2
    s2 = store.commit_bundle(s1.cursor, station_xyyaw=(0.5, 0.0, 0.0))
    s3 = store.commit_bundle(s2.cursor, station_xyyaw=(0.8, 0.0, 0.0))
    assert store.changes_since(s0.cursor).resnapshot_required is True
    b13 = store.changes_since(s1.cursor)
    assert b13.resnapshot_required is False
    assert [c.cursor.revision for c in b13.changes] == [2, 3]
    assert b13.snapshot is s3

    # Capacity guard in commit_bundle leaves state intact
    tiny = SceneStore("world", max_entities=1)
    ts0 = tiny.snapshot()
    with pytest.raises(SceneCapacityError):
        tiny.commit_bundle(
            ts0.cursor,
            poses=[
                PoseBundleItem("e1", T_a, "world", admitted, "t", "o1", "clk", 1),
                PoseBundleItem("e2", T_b, "world", admitted, "t", "o1", "clk", 1),
            ],
        )
    assert tiny.snapshot() is ts0


def test_multi_camera_multi_entity_single_revision_and_zero_shadow_state() -> None:
    boxes = [
        ((-0.10, -0.05, -0.03, 0.03, 0.0, 0.06), (210, 50, 50)),
        ((0.05, 0.10, -0.03, 0.03, 0.0, 0.06), (50, 200, 60)),
        ((-0.03, 0.03, 0.06, 0.11, 0.0, 0.06), (50, 80, 220)),
    ]
    c0 = _make_top_down_obs("c0", "f0", boxes, cam_xyz=(0.0, 0.0, 0.60), obs_ns=100)
    c1 = _make_top_down_obs("c1", "f0", boxes, cam_xyz=(0.05, 0.0, 0.60), obs_ns=100)
    c2 = _make_top_down_obs("c2", "f0", boxes, cam_xyz=(-0.05, 0.0, 0.60), obs_ns=100)

    ev = SpatialRelationEvaluator("ws_m1_atomic")
    # Zero private shadow state copies allowed!
    for forbidden in ("_entity_lifecycles", "_lifecycles_by_cursor", "_affordance_anchors", "_station_xyyaw"):
        assert not hasattr(ev, forbidden), f"SpatialRelationEvaluator must not keep shadow state `{forbidden}`"

    def _uv(view: CalibratedCameraObservation, xyz: tuple[float, float, float]) -> tuple[int, int]:
        u, v, _ = view.project_world_to_pixel(xyz)  # type: ignore[misc]
        return int(round(u)), int(round(v))

    c_start = ev.store.snapshot().cursor
    r0 = ev.register_baseline(
        {"c0": c0, "c1": c1, "c2": c2},
        entity_bindings={
            "red": ("c0", _uv(c0, (-0.075, 0.0, 0.06))),
            "green": ("c0", _uv(c0, (0.075, 0.0, 0.06))),
            "blue": ("c0", _uv(c0, (0.0, 0.085, 0.06))),
        },
        station_xyyaw=(0.0, 0.0, 0.0),
    )
    # 3 cameras + 3 entities MUST commit in ONE single `revision + 1`!
    assert r0.revision == c_start.revision + 1
    assert ev.store.snapshot().cursor == r0
    assert set(ev.store.snapshot().entity_lifecycles.keys()) == {"red", "green", "blue"}
    assert ev.station_xyyaw == (0.0, 0.0, 0.0)
    b0 = ev.store.changes_since(c_start)
    assert not b0.resnapshot_required
    assert all(ch.cursor == r0 for ch in b0.changes)
    assert {(ch.kind, ch.subject_id) for ch in b0.changes} == {
        ("semantic_view", "c0"),
        ("semantic_view", "c1"),
        ("semantic_view", "c2"),
        ("entity_lifecycle", "red"),
        ("entity_lifecycle", "green"),
        ("entity_lifecycle", "blue"),
    }

    # Ingest 3 updated cameras with 3 tracked entities -> STILL EXACTLY ONE `revision + 1`!
    c0_b = _make_top_down_obs("c0", "f1", boxes, cam_xyz=(0.0, 0.0, 0.60), obs_ns=200)
    c1_b = _make_top_down_obs("c1", "f1", boxes, cam_xyz=(0.05, 0.0, 0.60), obs_ns=200)
    c2_b = _make_top_down_obs("c2", "f1", boxes, cam_xyz=(-0.05, 0.0, 0.60), obs_ns=200)
    r1 = ev.ingest_observations({"c0": c0_b, "c1": c1_b, "c2": c2_b}, station_xyyaw=(0.1, 0.0, 0.0))
    assert r1.revision == r0.revision + 1
    assert ev.store.snapshot().cursor == r1
    assert ev.station_xyyaw == (0.1, 0.0, 0.0)
    b1 = ev.store.changes_since(r0)
    assert not b1.resnapshot_required
    assert all(ch.cursor == r1 for ch in b1.changes)
    assert {ch.subject_id for ch in b1.changes if ch.kind == "entity_lifecycle"} == {"red", "green", "blue"}

    # Affordance anchors live exclusively in SceneStore and no-op repeats do not burn revisions
    anc = ev.register_affordance_anchor("red:top", (-0.075, 0.0, 0.06), entity_id="red", kind="grasp_top", cursor=r1)
    rev_after_anc = ev.store.snapshot().cursor.revision
    assert ev.store.snapshot().affordance_anchors["red:top"] == anc
    ev.register_affordance_anchor("red:top", (-0.075, 0.0, 0.06), entity_id="red", kind="grasp_top", cursor=r1)
    assert ev.store.snapshot().cursor.revision == rev_after_anc  # Idempotent!


def test_runtime_ingest_frames_single_revision_zero_sidecar_and_shared_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = EvidenceSceneRuntime("world", voxel_size_m=0.008, max_retained_rgbd_revisions=2)
    for forbidden in ("_affordance_anchors", "_station_xyyaw"):
        assert not hasattr(rt, forbidden), f"EvidenceSceneRuntime must not keep shadow state `{forbidden}`"

    h, w = 80, 100
    k = np.array([[150.0, 0.0, 50.0], [0.0, 150.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = np.array(
        [[0.0, 1.0, 0.0, 0.30], [1.0, 0.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.60], [0.0, 0.0, 0.0, 1.00]],
        dtype=np.float64,
    )
    rgb0 = np.full((h, w, 3), 160, dtype=np.uint8)
    dep0 = np.full((h, w), 0.60, dtype=np.float32)
    dep0[34:46, 44:56] = 0.55  # 5 cm box at (0.30, 0.00, 0.05)
    rgb0[34:46, 44:56] = np.array([200, 70, 60], dtype=np.uint8)
    f0 = RGBDFrameInput("top", rgb0, dep0, k, T_wc)

    T_box = np.eye(4)
    T_box[:3, 3] = [0.30, 0.00, 0.025]
    c_init = rt.snapshot().cursor
    snap0_dict = rt.ingest_frames(
        [f0],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        entity_hints=[EntityObservationHint("box_a", T_box, shape_class="box", crop_radius_xy_m=0.05, crop_half_z_m=0.05)],
        station_xyyaw=(0.0, 0.0, 0.0),
    )
    # Surface + fixed_tabletop + box_a + station MUST commit in ONE atomic `revision + 1`!
    assert snap0_dict["schema_version"] == 2
    assert snap0_dict["cursor"]["revision"] == c_init.revision + 1
    assert snap0_dict["station_xyyaw"] == [0.0, 0.0, 0.0]
    changes0 = rt.changes_since(**rt._cursor_dict(c_init))
    assert not changes0["resnapshot_required"]
    assert {c["cursor"]["revision"] for c in changes0["changes"]} == {1}
    assert any(c["kind"] == "surface" and c["subject_id"] == "tabletop" for c in changes0["changes"])
    assert any(c["kind"] == "entity_pose" and c["subject_id"] == "fixed_tabletop" for c in changes0["changes"])

    # Shared evaluator shares exact same SceneStore!
    ev = rt.create_relation_evaluator()
    assert ev.store is rt.store
    rt.publish_entity_lifecycle("knob", (0.30, 0.00, 0.05), state="in_fov_verified", observing_camera_id="top")
    rt.register_affordance_anchor("knob:act", (0.30, 0.00, 0.05), entity_id="knob", kind="press")
    assert ev.get_entity_lifecycle("knob").state == "in_fov_verified"
    assert "knob:act" in ev.affordance_anchors

    # Unverified new xyz on runtime.publish_entity_lifecycle MUST NOT retain old last_verified_cursor
    unver = rt.publish_entity_lifecycle("knob", (0.99, 0.99, 0.05), state="unknown")
    assert unver["lifecycle"]["last_verified_cursor"] is None

    # Ingest second frame with +18 mm change
    dep1 = dep0.copy()
    dep1[34:46, 44:56] = 0.532
    f1 = RGBDFrameInput("top", rgb0.copy(), dep1, k, T_wc)
    snap1_dict = rt.ingest_frames(
        [f1],
        clock_id="sim-clk",
        observation_ns=20_000_000,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
    )

    # Prove ZERO throwaway SpatialRelationEvaluator instantiation in project_active_entities & assess_local_roi_change!
    def _forbid_eval_init(*_args, **_kwargs):
        raise AssertionError("EvidenceSceneRuntime must NOT instantiate throwaway SpatialRelationEvaluator!")

    monkeypatch.setattr(SpatialRelationEvaluator, "__init__", _forbid_eval_init)
    proj = rt.project_active_entities("top", include_affordances=True)
    assert any(a["point_id"] == "knob:act" for a in proj["affordances"])
    roi = rt.assess_local_roi_change(
        (0.30, 0.00, 0.05),
        0.030,
        before_cursor=snap0_dict["cursor"],
        after_cursor=snap1_dict["cursor"],
    )
    assert roi["decision"] == "changed", roi
    assert roi["depth_delta_m"] is not None and roi["depth_delta_m"] >= 0.015

    # Bounded sliding-window eviction: 3rd RGB-D capture evicts 1st (`max_retained_rgbd_revisions=2`)
    f2 = RGBDFrameInput("top", rgb0.copy(), dep1.copy(), k, T_wc)
    snap2_dict = rt.ingest_frames(
        [f2],
        clock_id="sim-clk",
        observation_ns=30_000_000,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
    )
    evicted_roi = rt.assess_local_roi_change(
        (0.30, 0.00, 0.05),
        0.030,
        before_cursor=snap0_dict["cursor"],
        after_cursor=snap2_dict["cursor"],
    )
    assert evicted_roi["decision"] == "unavailable"
    retained_roi = rt.assess_local_roi_change(
        (0.30, 0.00, 0.05),
        0.030,
        before_cursor=snap1_dict["cursor"],
        after_cursor=snap2_dict["cursor"],
    )
    assert retained_roi["decision"] == "unchanged"


def test_concurrent_readers_never_see_torn_bundle_commit() -> None:
    store = SceneStore("world")
    stop = Event()
    torn_observed: list[tuple[int, set[float]]] = []

    def reader() -> None:
        while not stop.is_set():
            snap = store.snapshot()
            if snap.entity_lifecycles:
                xs = {round(rec.world_xyz_m[0], 4) for rec in snap.entity_lifecycles.values() if rec.world_xyz_m is not None}
                if len(xs) != 1 or len(snap.entity_lifecycles) != 3:
                    torn_observed.append((snap.cursor.revision, xs))

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(reader) for _ in range(3)]
        try:
            for step in range(1, 41):
                head = store.snapshot()
                nxt = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
                x_val = float(step) * 0.01
                store.commit_bundle(
                    head.cursor,
                    entity_lifecycles={
                        f"e{i}": EntityLifecycleRecord(
                            f"e{i}", "in_fov_verified", (x_val, float(i) * 0.1, 0.05), nxt, fov_status="in_fov"
                        )
                        for i in range(3)
                    },
                    station_xyyaw=(x_val, 0.0, 0.0),
                )
        finally:
            stop.set()
            for fut in futs:
                fut.result()

    assert torn_observed == [], f"Reader observed torn multi-entity state: {torn_observed}"
    assert store.snapshot().cursor.revision == 40
