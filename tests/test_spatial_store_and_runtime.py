"""MVCC SceneStore, Schema v2 atomic bundles, single-source-of-truth, eviction safety, and clock switching."""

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
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.contact_verification import verify_contact_against_evaluator
from evidencescene.spatial_relations import WorkspaceRegion3D
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import (
    RevisionConflict,
    SceneCursor,
    get_depth_verification_count,
    reset_depth_verification_count,
)
from evidencescene.volumetric import EntityMaskHint2D
import math
from typing import Sequence
from evidencescene import (
    IngestConfig,
    LiftEvacuationCheck,
    ReceptacleSpec,
    RelocateEntity,
    RelocationCheck,
    RobotState,
    RoiChangeQuery,
)
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.client import SceneClient
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.spatial_state import RevisionConflict
from scipy import ndimage
from evidencescene.spatial_relations.geometry import _inward_inset_polygon_xy
from evidencescene.spatial_runtime import EntityMaskHint2D, PlaneHint
from evidencescene.volumetric import Capsule3D
from evidencescene.volumetric.tracking_4d import _scan_workspace_clusters
from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

from evidencescene.protocol.requests import SceneOpenParams


# --- Consolidated from test_v4_m1_unified_store.py ---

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
        ("bound_entity", "red"),
        ("bound_entity", "green"),
        ("bound_entity", "blue"),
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
    # The knob at z=0.05 is genuinely measured by `top` (depth 0.55 m from a camera at
    # z=0.60), so a verified state is corroborable; `fov_status` must be stated explicitly.
    rt.publish_entity_lifecycle(
        "knob",
        (0.30, 0.00, 0.05),
        state="in_fov_verified",
        fov_status="in_fov",
        observing_camera_id="top",
    )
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



# --- Consolidated from test_v4_p0_single_source_truth.py ---

def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - pos
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.99:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(1e-9, float(np.linalg.norm(right)))
    down = np.cross(fwd, right)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = pos
    return T


def _render_boxes_frame(
    camera_id: str,
    *,
    width: int = 160,
    height: int = 120,
    fx: float = 180.0,
    fy: float = 180.0,
    world_from_camera: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    table_z: float = 0.0,
    mount: str = "head",
) -> RGBDFrameInput:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    R = world_from_camera[:3, :3]
    o = world_from_camera[:3, 3]
    dirs_w = dirs_cam @ R.T

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 175, dtype=np.uint8)

    dz_w = dirs_w[:, :, 2]
    hit_plane = np.abs(dz_w) > 1e-7
    t_plane = np.where(hit_plane, (table_z - o[2]) / np.where(hit_plane, dz_w, 1.0), np.inf)
    valid_p = hit_plane & (t_plane > 0.05) & (t_plane < 2.5)
    depth = np.where(valid_p, t_plane, depth)

    for (x0, x1, y0, y1, z0, z1), color in boxes:
        tmin = np.full((height, width), 0.05, dtype=np.float64)
        tmax = np.full((height, width), 3.5, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = dirs_w[:, :, ax]
            o_ax = float(o[ax])
            safe = np.abs(d_ax) > 1e-9
            inv_d = np.where(safe, 1.0 / np.where(safe, d_ax, 1.0), 0.0)
            t1 = np.where(safe, (b0 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), -np.inf, np.inf))
            t2 = np.where(safe, (b1 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), np.inf, np.inf))
            tmin = np.maximum(tmin, np.minimum(t1, t2))
            tmax = np.minimum(tmax, np.maximum(t1, t2))
        hit = (tmax >= tmin) & (tmin < depth)
        if np.any(hit):
            depth = np.where(hit, tmin, depth)
            rgb[hit] = np.array(color, dtype=np.uint8)

    return RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=np.where(np.isfinite(depth), depth, np.nan).astype(np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=world_from_camera,
        mount=mount,
    )


def test_es_z8u_single_write_ingest_frames_serves_evaluator_affordance_and_projection() -> None:
    """Official Pillar 5 path: single rt.ingest_frames(...) immediately serves evaluator, affordance, contact & projection."""
    rt = EvidenceSceneRuntime("world", scene_id="robocasa_ep_001", voxel_size_m=0.008)
    assert rt.frame_id == "world"
    assert rt.scene_id == "robocasa_ep_001"
    assert rt.snapshot().cursor.scene_id == "robocasa_ep_001"

    ev = rt.create_relation_evaluator(patch_radius=1)
    assert ev.store is rt.store
    assert ev.scene_id == "robocasa_ep_001"
    # Private shadow-state split-brain MUST be eliminated
    assert not hasattr(ev, "_records_by_cursor")
    assert "_bound_entities" not in ev.__dict__
    assert "_regions" not in ev.__dict__
    assert "_latest_record" not in ev.__dict__

    T_top = _look_at_opencv((0.0, -0.32, 0.56), (0.0, 0.0, 0.03))
    box = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.07), (210, 55, 50))
    frame = _render_boxes_frame("head", world_from_camera=T_top, boxes=[box], mount="head")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    snap0 = rt.ingest_frames(
        [frame],
        clock_id="sim-clk",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
        enable_tracking=True,
        detect_intruders=True,
    )
    # Single atomic revision + 1 for surfels + semantic_views + entity_states_3d + clearance + 4D tracks!
    assert snap0["cursor"] == {"scene_id": "robocasa_ep_001", "epoch": 0, "revision": 1}
    assert "head" in rt.snapshot().semantic_views
    assert "tracking" in snap0
    assert snap0["tracking"]["cursor"] == snap0["cursor"]
    assert snap0["tracking"]["intruder_verdict"]["detected"] is False
    assert len(snap0["tracking"]["events"]) == 0
    assert len(snap0["entity_states_3d"]) == 1
    assert len(rt.snapshot().entity_tracks_4d) == 1

    # NO ev.register_baseline / NO ev.ingest_observations needed!
    # Project box top center (0.0, 0.0, 0.07) into camera pixel coordinates to bind_entity
    rec0 = ev._resolve_record(snap0["cursor"])
    assert rec0 is not None
    proj_uv = rec0.views["head"].project_world_to_pixel(np.array([0.0, 0.0, 0.07]))
    assert proj_uv is not None
    u_px, v_px = int(round(proj_uv[0])), int(round(proj_uv[1]))

    bound = ev.bind_entity("red_block", "head", (u_px, v_px))
    assert bound is not None
    assert abs(bound.world_xyz_m[2] - 0.07) <= 0.015

    # AffordanceAnalyzer(ev) immediately works AND reuses pinned VerifiedDepthBuffer (0 SHA-256)!
    analyzer = AffordanceAnalyzer(ev)
    reset_depth_verification_count()
    aff = analyzer.query_entity_affordances(
        "red_block",
        contact_mode="auto",
        decision_ns=110_000_000,
        decision_clock_id="sim-clk",
        maximum_age_ns=50_000_000,
    )
    assert aff.decision == "ready", aff
    assert aff.contact_mode == "auto"
    assert aff.best_proposal is not None

    cont = ev.assess_surface_continuity("red_block")
    assert cont.status == "stationary", cont

    cor = ev.assess_approach_clearance((-0.18, 0.0, 0.16), (0.18, 0.0, 0.16), corridor_radius_m=0.025)
    assert cor.decision == "clear", cor
    assert get_depth_verification_count() == 0

    # Pure-geometry projection works on both runtime and evaluator and includes Pillar 1 entities
    proj_rt = rt.project_active_entities("head")
    proj_ev = ev.project_active_entities("head")
    assert any(e["entity_id"] == "red_block" for e in proj_rt["entities"])
    assert any(e["entity_id"] == "red_block" for e in proj_ev.to_dict()["entities"])

    # Second evaluator attached to the same runtime sees identical bound_entities & regions (zero split-brain)
    reg = WorkspaceRegion3D(
        region_id="counter",
        mode="support_surface",
        support_plane_z_m=0.0,
        floor_z_m=0.0,
        rim_z_m=0.0,
        outer_bounds_xy_m=(-0.25, 0.25, -0.25, 0.25),
        interior_bounds_xy_m=(-0.20, 0.20, -0.20, 0.20),
        center_xy_m=(0.0, 0.0),
        source_observation=rec0.supporting["head"],
    )
    ev.register_region(reg)
    ev2 = rt.create_relation_evaluator(patch_radius=1)
    assert "red_block" in ev2.bound_entities
    assert ev2.region("counter") == reg

    # Runtime reset atomically invalidates evaluator state & prior cursors
    rt.reset(reason="episode_end")
    assert ev.bound_entities == {}
    assert ev2.bound_entities == {}
    assert ev.regions == {}
    assert ev._latest_record is None
    with pytest.raises(RevisionConflict):
        ev.assess_surface_continuity("red_block", cursor=SceneCursor("robocasa_ep_001", 0, 1))


def test_es_z8u_atomic_ingest_with_tracking_and_zero_false_intruders_above_max_entities() -> None:
    """Cluttered >max_entities static scene and mask-assisted static background emit ZERO false intruders;
    genuinely new dynamic intruders ARE immediately detected.
    """
    # Overhead camera with wide view showing a 6x6 grid = 36 distinct static blocks (> default max_entities=32!)
    T_top = _look_at_opencv((0.0, -0.02, 1.05), (0.0, 0.0, 0.02))
    static_36: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = []
    xs = np.linspace(-0.30, 0.30, 6)
    ys = np.linspace(-0.25, 0.25, 6)
    for ix, cx in enumerate(xs):
        for iy, cy in enumerate(ys):
            col = (50 + (ix * 35) % 190, 50 + (iy * 35) % 190, 80 + ((ix + iy) * 25) % 160)
            static_36.append(((cx - 0.022, cx + 0.022, cy - 0.022, cy + 0.022, 0.0, 0.055), col))

    frame_36 = _render_boxes_frame(
        "overhead",
        width=240,
        height=180,
        fx=230.0,
        fy=230.0,
        world_from_camera=T_top,
        boxes=static_36,
    )
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    rt = EvidenceSceneRuntime("world", scene_id="cluttered_kitchen")
    s0 = rt.ingest_frames(
        [frame_36],
        clock_id="sim",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
        entity_graph_max_entities=12,  # Forces 24+ untracked static background blocks!
    )
    assert s0["cursor"]["revision"] == 1
    assert len(s0["entity_states_3d"]) == 12
    assert s0["tracking"]["intruder_verdict"]["detected"] is False, s0["tracking"]["intruder_verdict"]
    assert not any(e["kind"] == "intruder_interference" for e in s0["tracking"]["events"])

    # Re-feeding the exact same static frame into track_step AND ingest_frames(..., enable_tracking=True): ZERO false alarms!
    tr1 = rt.track_step([frame_36], clock_id="sim", observation_ns=133_000_000, detect_intruders=True)
    assert tr1.intruder_verdict.detected is False, tr1.intruder_verdict
    assert not any(e.kind == "intruder_interference" for e in tr1.events)

    s2 = rt.ingest_frames(
        [frame_36],
        clock_id="sim",
        observation_ns=166_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
        entity_graph_max_entities=12,
    )
    assert s2["cursor"]["revision"] == 3
    assert s2["tracking"]["intruder_verdict"]["detected"] is False, s2["tracking"]["intruder_verdict"]

    # Mask-assisted mode with unmasked static background appliance + genuinely NEW dynamic intruder
    T_cam = _look_at_opencv((0.0, -0.42, 0.58), (0.0, 0.0, 0.04))
    target_mug = ((-0.12, -0.06, -0.03, 0.03, 0.0, 0.08), (220, 45, 45))
    static_toaster = ((0.14, 0.24, -0.04, 0.04, 0.0, 0.11), (110, 115, 125))
    f_mask0 = _render_boxes_frame("head", width=160, height=120, fx=160.0, fy=160.0, world_from_camera=T_cam, boxes=[target_mug, static_toaster])
    # Mask ONLY target_mug (red pixels)
    mug_mask = (f_mask0.rgb_u8[:, :, 0] > 180) & (f_mask0.rgb_u8[:, :, 1] < 80)

    rt_m = EvidenceSceneRuntime("world", scene_id="mask_assisted_kitchen")
    sm0 = rt_m.ingest_frames(
        [f_mask0],
        clock_id="sim",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        mask_hints=[EntityMaskHint2D("head", mug_mask, hint_id="h0", source_id="sam", entity_id_hint="red_mug")],
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
    )
    assert sm0["cursor"]["revision"] == 1
    assert sm0["tracking"]["intruder_verdict"]["detected"] is False, sm0["tracking"]["intruder_verdict"]

    # Now a genuinely NEW human hand enters near red_mug at (0.01, 0.0, 0.09) -> MUST detect intruder_interference!
    intruder_hand = ((-0.02, 0.05, -0.03, 0.03, 0.04, 0.12), (210, 175, 145))
    f_intr = _render_boxes_frame(
        "head",
        width=160,
        height=120,
        fx=160.0,
        fy=160.0,
        world_from_camera=T_cam,
        boxes=[target_mug, static_toaster, intruder_hand],
    )
    sm1 = rt_m.ingest_frames(
        [f_intr],
        clock_id="sim",
        observation_ns=133_000_000,
        stride=1,
        plane_hint=plane,
        mask_hints=[EntityMaskHint2D("head", mug_mask, hint_id="h1", source_id="sam", entity_id_hint="red_mug")],
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
    )
    assert sm1["cursor"]["revision"] == 2
    assert sm1["tracking"]["intruder_verdict"]["detected"] is True, sm1["tracking"]["intruder_verdict"]
    assert any(
        e["kind"] == "intruder_interference" and e["entity_id"] == "red_mug"
        for e in sm1["tracking"]["events"]
    ), sm1["tracking"]["events"]


def test_es_z8u_verify_contact_reads_retained_historical_cursors_and_fails_closed_on_reset_or_eviction() -> None:
    """verify_contact / verify_contact_event read-only verifies retained historical cursors even after head advances."""
    rt = EvidenceSceneRuntime("world", scene_id="contact_hist", voxel_size_m=0.006, max_retained_rgbd_revisions=2)
    ev = rt.create_relation_evaluator()
    T_top = np.array(
        [
            [0.0, 1.0, 0.0, 0.30],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.70],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    box = ((0.26, 0.34, -0.04, 0.04, 0.0, 0.06), (210, 75, 55))
    f_box = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[box])
    f_empty = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[])

    # Rev 1: box present at z = 0.06 m
    s1 = rt.ingest_frames(
        [f_box],
        clock_id="sim",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    cur1 = s1["cursor"]
    assert cur1["revision"] == 1

    # Rev 2: separate track_step advances head revision past cur1!
    tr2 = rt.track_step([f_box], clock_id="sim", observation_ns=133_000_000)
    assert tr2.cursor.revision == 2

    # Rev 3: box removed -> tabletop empty at z = 0.0 m
    s3 = rt.ingest_frames(
        [f_empty],
        clock_id="sim",
        observation_ns=166_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    cur3 = s3["cursor"]
    assert cur3["revision"] == 3

    contact_at_box_top = {
        "contact_point_xyz_m": [0.30, 0.00, 0.061],
        "post_stop_state": "sustained_preload",
        "setpoint_lag_xyz_m": [0.0, 0.0, -0.004],
        "evidence_source": "simulator",
    }

    # Historical retained cursor rev 1 (box WAS present) MUST NOT throw RevisionConflict!
    hit_hist = rt.verify_contact(contact_at_box_top, expected_cursor=cur1)
    assert hit_hist["verdict"] == "expected_surface_contact", hit_hist
    assert hit_hist["consistent"] is True
    assert hit_hist["cursor"]["revision"] == 1

    hit_hist_kw = rt.verify_contact(contact_at_box_top, cursor=cur1)
    assert hit_hist_kw["verdict"] == "expected_surface_contact"
    assert hit_hist_kw["cursor"]["revision"] == 1

    hit_ev = verify_contact_against_evaluator(ev, contact_at_box_top, expected_cursor=cur1)
    assert hit_ev.verdict == "expected_surface_contact"
    assert hit_ev.cursor["revision"] == 1

    # Current cursor rev 3 (box REMOVED) detects free-space contradiction!
    free_now = rt.verify_contact(contact_at_box_top, expected_cursor=cur3)
    assert free_now["verdict"] == "unexpected_free_space_obstruction", free_now
    assert free_now["ray_free_contradiction"] is True
    assert free_now["cursor"]["revision"] == 3

    # Future / non-existent revision MUST fail closed with RevisionConflict
    with pytest.raises(RevisionConflict):
        rt.verify_contact(contact_at_box_top, expected_cursor={"scene_id": "contact_hist", "epoch": 0, "revision": 99})

    # Evicting rev 1 from RGB-D ring buffer (`max_retained_rgbd_revisions=2`) MUST fail closed with RevisionConflict!
    f_empty2 = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[])
    rt.ingest_frames([f_empty2], clock_id="sim", observation_ns=200_000_000, stride=1, plane_hint=plane)
    with pytest.raises(RevisionConflict):
        rt.verify_contact(contact_at_box_top, expected_cursor=cur1)

    # Epoch reset MUST fail closed with RevisionConflict on any prior-epoch cursor
    rt.reset(reason="episode_boundary")
    with pytest.raises(RevisionConflict):
        rt.verify_contact(contact_at_box_top, expected_cursor=cur3)


def test_atomic_ingest_with_tracking_vanished_entity_not_resurrected_and_delta_observed_free() -> None:
    """Regression for wt_zpw4qfjp5hx1: when an entity disappears from view under
    ingest_frames(enable_entity_graph=True, enable_tracking=True), DynamicTracker4D MUST NOT
    resurrect a zombie visibility='verified' state and compute_scene_delta MUST report
    disappeared_observed_free (never stationary).
    """
    rt = EvidenceSceneRuntime(frame_id="world", scene_id="vanish_track_reg")
    T_top = np.array(
        [
            [1.0, 0.0, 0.0, 0.30],
            [0.0, -1.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.72],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    carrot = ((0.27, 0.33, -0.03, 0.03, 0.0, 0.06), (230, 110, 35))
    f_present = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[carrot])
    f_empty = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[])

    s1 = rt.ingest_frames(
        [f_present],
        clock_id="sim",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
    )
    cur1 = s1["cursor"]
    assert len(s1["entity_states_3d"]) == 1
    eid = next(iter(s1["entity_states_3d"].keys()))

    # Entity removed -> tabletop observed completely empty
    s2 = rt.ingest_frames(
        [f_empty],
        clock_id="sim",
        observation_ns=200_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
    )
    cur2 = s2["cursor"]
    assert eid not in s2["entity_states_3d"], f"Vanished entity {eid} was resurrected as zombie: {s2['entity_states_3d']}"
    lc2 = rt.snapshot().entity_lifecycles.get(eid)
    assert lc2 is not None and lc2.state == "missing_after_revisit", lc2

    delta = rt.compute_scene_delta(cur1, cur2)
    ent_delta = delta.entity_deltas.get(eid)
    assert ent_delta is not None, delta
    assert ent_delta.delta_class == "disappeared_observed_free", ent_delta


def _tabletop_overhead_frame(
    box_height_mm: int | None,
    *,
    width: int = 96,
    height: int = 96,
    cam_xyz: tuple[float, float, float] = (0.0, 0.0, 0.60),
    box_half_xy_m: float = 0.04,
) -> RGBDFrameInput:
    T_top = np.array(
        [
            [1.0, 0.0, 0.0, cam_xyz[0]],
            [0.0, -1.0, 0.0, cam_xyz[1]],
            [0.0, 0.0, -1.0, cam_xyz[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    boxes = (
        [((-box_half_xy_m, box_half_xy_m, -box_half_xy_m, box_half_xy_m, 0.0, box_height_mm / 1000.0), (215, 65, 50))]
        if box_height_mm is not None
        else []
    )
    return _render_boxes_frame(
        "overhead",
        width=width,
        height=height,
        fx=120.0,
        fy=120.0,
        world_from_camera=T_top,
        boxes=boxes,
    )


def test_es_1nf_evicted_rgbd_projection_fails_closed_without_leaking_current_frame() -> None:
    """es-1nf: Once historical RGB-D views are evicted, projecting by camera_id at the old cursor MUST raise
    RevisionConflict rather than silently projecting the newer head frame stamped with the old revision.
    """
    rt = EvidenceSceneRuntime("world", scene_id="es1nf_proj", max_retained_rgbd_revisions=1)
    ev = rt.create_relation_evaluator(patch_radius=1)
    f_box = _tabletop_overhead_frame(40)
    f_empty = _tabletop_overhead_frame(None)

    s1 = rt.ingest_frames([f_box], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=False)
    r1 = s1["cursor"]
    p1_before = rt.project_active_entities("overhead", cursor=r1, query_points_xyz_m={"target": (0.0, 0.0, 0.04)})
    assert p1_before["scene_cursor"]["revision"] == r1["revision"]
    assert p1_before["query_points"][0]["occlusion_status"] == "visible_surface", p1_before
    assert abs(p1_before["query_points"][0]["measured_depth_m"] - 0.56) <= 0.005, p1_before
    obs_id_r1 = p1_before["observation_id"]

    # Pure-semantic commit sharing R1's observation remains readable before eviction
    ev.bind_entity("cube", "overhead", (48, 48))
    r1_sem = rt.snapshot().cursor
    p1_sem = rt.project_active_entities("overhead", cursor=r1_sem, query_points_xyz_m={"target": (0.0, 0.0, 0.04)})
    assert p1_sem["observation_id"] == obs_id_r1
    assert p1_sem["query_points"][0]["occlusion_status"] == "visible_surface"

    # R2 evicts R1's RGB-D buffer (`max_retained_rgbd_revisions=1`)
    s2 = rt.ingest_frames([f_empty], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=False)
    r2 = s2["cursor"]

    with pytest.raises(RevisionConflict):
        rt.project_active_entities("overhead", cursor=r1, query_points_xyz_m={"target": (0.0, 0.0, 0.04)})
    with pytest.raises(RevisionConflict):
        ev.project_active_entities("overhead", cursor=r1, query_points_xyz_m={"target": (0.0, 0.0, 0.04)})
    with pytest.raises(RevisionConflict):
        rt.project_active_entities("overhead", cursor=r1_sem, query_points_xyz_m={"target": (0.0, 0.0, 0.04)})

    # Current R2 and pure-semantic revisions sharing R2's observation remain readable
    p2 = rt.project_active_entities("overhead", cursor=r2, query_points_xyz_m={"target": (0.0, 0.0, 0.04)})
    assert p2["scene_cursor"]["revision"] == r2["revision"]
    assert p2["observation_id"] != obs_id_r1
    assert p2["query_points"][0]["occlusion_status"] == "free_space"
    assert abs(p2["query_points"][0]["measured_depth_m"] - 0.60) <= 0.005, p2


def test_es_gj9_bind_entity_on_historical_cursor_preserves_provenance_and_never_fabricates_verified() -> None:
    """es-gj9: Binding an entity from an older cursor MUST preserve true observation provenance and
    ONLY report in_fov_verified when current head evidence supports it (covering removal, camera move,
    persistent object, and normal same-frame binding).
    """
    # 1. Object removed before historical bind -> missing_after_revisit, last_verified_cursor == R1, age_revisions > 0
    rt = EvidenceSceneRuntime("world", scene_id="esgj9_rem")
    ev = rt.create_relation_evaluator(patch_radius=1)
    rt.ingest_frames([_tabletop_overhead_frame(80)], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=False)
    r1 = rt.snapshot().cursor
    rt.ingest_frames([_tabletop_overhead_frame(None)], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=False)
    r2 = rt.snapshot().cursor
    assert r2.revision == r1.revision + 1

    bound = ev.bind_entity("part", "overhead", (48, 48), cursor=r1)
    assert bound is not None
    snap3 = rt.snapshot()
    lc3 = snap3.entity_lifecycles["part"]
    assert lc3.state == "missing_after_revisit", lc3
    assert lc3.last_verified_cursor == r1, lc3
    assert lc3.age_revisions == snap3.cursor.revision - r1.revision and lc3.age_revisions >= 2, lc3
    assert lc3.metrics["bound_from_cursor"]["revision"] == r1.revision

    # 2. Camera moved away before historical bind -> remembered_out_of_fov, last_verified_cursor == R1, age_revisions > 0
    rt_mv = EvidenceSceneRuntime("world", scene_id="esgj9_move")
    ev_mv = rt_mv.create_relation_evaluator(patch_radius=1)
    rt_mv.ingest_frames([_tabletop_overhead_frame(80, cam_xyz=(0.0, 0.0, 0.60))], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=False)
    r1_mv = rt_mv.snapshot().cursor
    rt_mv.ingest_frames([_tabletop_overhead_frame(80, cam_xyz=(1.50, 1.50, 0.60))], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=False)
    ev_mv.bind_entity("part_oof", "overhead", (48, 48), cursor=r1_mv)
    lc_oof = rt_mv.snapshot().entity_lifecycles["part_oof"]
    assert lc_oof.state == "remembered_out_of_fov", lc_oof
    assert lc_oof.last_verified_cursor == r1_mv, lc_oof
    assert lc_oof.age_revisions >= 2, lc_oof

    # 3. Object STILL present in R2 -> historical bind re-verified by current evidence -> in_fov_verified
    rt_ok = EvidenceSceneRuntime("world", scene_id="esgj9_still")
    ev_ok = rt_ok.create_relation_evaluator(patch_radius=1)
    rt_ok.ingest_frames([_tabletop_overhead_frame(80)], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=False)
    r1_ok = rt_ok.snapshot().cursor
    rt_ok.ingest_frames([_tabletop_overhead_frame(80)], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=False)
    ev_ok.bind_entity("part_still", "overhead", (48, 48), cursor=r1_ok)
    lc_still = rt_ok.snapshot().entity_lifecycles["part_still"]
    assert lc_still.state == "in_fov_verified", lc_still
    assert lc_still.age_revisions == 0, lc_still
    assert lc_still.metrics["bound_from_cursor"]["revision"] == r1_ok.revision

    # 4. Normal same-frame binding -> in_fov_verified, age_revisions == 0
    ev_ok.bind_entity("part_now", "overhead", (48, 48))
    lc_now = rt_ok.snapshot().entity_lifecycles["part_now"]
    assert lc_now.state == "in_fov_verified", lc_now
    assert lc_now.age_revisions == 0, lc_now


def test_es_m4e_shared_evaluator_rgbd_honors_byte_budget_and_deduplication() -> None:
    """es-m4e: Shared evaluator ingest_observations and runtime ingest_frames MUST share the exact same
    RGB-D byte-budgeted buffer pool, deduplicate identical frames, and evict over-budget history.
    """
    from evidencescene.spatial_relations import CalibratedCameraObservation

    rt = EvidenceSceneRuntime("world", scene_id="esm4e_budget", max_retained_rgbd_bytes=100_000)
    ev = rt.create_relation_evaluator(patch_radius=1)

    cursors = []
    for t in range(4):
        f = _tabletop_overhead_frame(16 + 8 * t)
        obs = CalibratedCameraObservation(
            camera_id="overhead",
            observation_id=f"o{t}",
            rgb=f.rgb_u8,
            depth_m=f.depth_m,
            intrinsics_matrix=f.intrinsics_3x3,
            camera_position_m=(0.0, 0.0, 0.60),
            camera_quaternion_wxyz=(0.0, 1.0, 0.0, 0.0),
            sensor_clock_id="cam",
            observation_ns=t * 1_000_000,
            camera_convention="opencv",
        )
        cursors.append(ev.ingest_observations({"overhead": obs}))

    stats = rt.rgbd_retention_stats()
    assert stats["retained_revisions"] == 1, stats
    assert stats["unique_buffers"] == 1, stats
    assert 0 < stats["retained_bytes"] <= 100_000, stats
    assert stats["evicted_for_bytes"] == 3, stats
    # Evicted historical revision R1 MUST be unreadable
    with pytest.raises(RevisionConflict):
        rt.project_active_entities("overhead", cursor=cursors[0])
    # Latest revision remains readable
    latest_proj = rt.project_active_entities("overhead", cursor=cursors[-1])
    assert latest_proj["observation_id"] == "o3"

    # Mixed write paths sharing IDENTICAL frame bytes MUST deduplicate without double charging
    rt_mix = EvidenceSceneRuntime("world", scene_id="esm4e_mix", max_retained_rgbd_bytes=100_000)
    ev_mix = rt_mix.create_relation_evaluator(patch_radius=1)
    f_same = _tabletop_overhead_frame(40)
    c_rt = rt_mix.ingest_frames([f_same], clock_id="cam", observation_ns=10, enable_entity_graph=False, enable_clearance_field=False)["cursor"]
    bytes_after_first = rt_mix.rgbd_retention_stats()["retained_bytes"]
    obs_same = CalibratedCameraObservation(
        camera_id="overhead",
        observation_id="o_same",
        rgb=f_same.rgb_u8,
        depth_m=f_same.depth_m,
        intrinsics_matrix=f_same.intrinsics_3x3,
        camera_position_m=(0.0, 0.0, 0.60),
        camera_quaternion_wxyz=(0.0, 1.0, 0.0, 0.0),
        sensor_clock_id="cam",
        observation_ns=20,
        camera_convention="opencv",
    )
    c_ev = ev_mix.ingest_observations({"overhead": obs_same})
    mix_stats = rt_mix.rgbd_retention_stats()
    assert mix_stats["retained_revisions"] == 2, mix_stats
    assert mix_stats["unique_buffers"] == 1, mix_stats
    assert mix_stats["retained_bytes"] == bytes_after_first, mix_stats
    assert mix_stats["shared_observation_hits"] >= 1, mix_stats
    assert rt_mix.project_active_entities("overhead", cursor=c_rt)["scene_cursor"]["revision"] == c_rt["revision"]
    assert rt_mix.project_active_entities("overhead", cursor=c_ev)["observation_id"] == "o_same"

    # Latest single-frame exception even when one frame exceeds budget
    rt_tiny = EvidenceSceneRuntime("world", scene_id="esm4e_tiny", max_retained_rgbd_bytes=10_000)
    ev_tiny = rt_tiny.create_relation_evaluator(patch_radius=1)
    c_tiny = ev_tiny.ingest_observations({"overhead": obs_same})
    assert rt_tiny.rgbd_retention_stats()["retained_revisions"] == 1
    assert rt_tiny.project_active_entities("overhead", cursor=c_tiny)["observation_id"] == "o_same"


def test_es_4hi_historical_verify_contact_preserves_per_revision_evidence_source() -> None:
    """es-4hi: verify_contact on a retained historical cursor MUST preserve that revision's own
    evidence_source independently of subsequent writes in either direction (sensor->simulator and simulator->sensor).
    """
    receipt = {
        "contact_point_xyz_m": [0.0, 0.0, 0.041],
        "post_stop_state": "sustained_preload",
        "setpoint_lag_xyz_m": [0.0, 0.0, -0.004],
    }
    f_box = _tabletop_overhead_frame(40)

    for src1, src2 in (("sensor", "simulator"), ("simulator", "sensor")):
        rt = EvidenceSceneRuntime("world", scene_id=f"es4hi_{src1}_{src2}")
        r1 = rt.ingest_frames(
            [f_box],
            clock_id="cam",
            observation_ns=0,
            evidence_source=src1,
            enable_entity_graph=False,
            enable_clearance_field=False,
        )["cursor"]
        v1_before = rt.verify_contact(receipt, cursor=r1)
        assert v1_before["verdict"] == "expected_surface_contact", v1_before
        assert v1_before["evidence_source"] == src1, v1_before

        # Ingest identical observation with opposite evidence_source
        r2 = rt.ingest_frames(
            [f_box],
            clock_id="cam",
            observation_ns=1_000_000,
            evidence_source=src2,
            enable_entity_graph=False,
            enable_clearance_field=False,
        )["cursor"]
        v1_after = rt.verify_contact(receipt, cursor=r1)
        v2_now = rt.verify_contact(receipt, cursor=r2)
        v_head = rt.verify_contact(receipt)

        assert v1_after["verdict"] == "expected_surface_contact", v1_after
        assert v1_after["cursor"]["revision"] == r1["revision"]
        assert v1_after["evidence_source"] == src1, f"Historical R1 evidence_source drifted: {v1_after}"
        assert v2_now["evidence_source"] == src2, v2_now
        assert v_head["evidence_source"] == src2, v_head



# --- Consolidated from test_v48_intent_canonicalizer_and_eviction_safety.py ---

def _look_at_world_from_camera(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= max(1e-9, float(np.linalg.norm(z_axis)))
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= max(1e-9, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _render_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    spheres: Sequence[tuple[tuple[float, float, float], float, tuple[int, int, int], str]] = (),
    cylinders: Sequence[tuple[tuple[float, float], float, float, float, float, tuple[int, int, int], str]] = (),
    floor_z: float = 0.0,
    width: int = 180,
    height: int = 140,
    fx: float = 220.0,
    fy: float = 220.0,
    mount: str = "head",
    observation_ns: int = 1_000_000,
    salt_px: int = 0,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast AABBs, spheres, and hollow/solid cylinders onto a planar tabletop."""
    T_wc = _look_at_world_from_camera(cam_pos, target)
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ T_wc[:3, :3].T
    o_w = T_wc[:3, 3]

    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 215, dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)
    labels: list[str] = []

    # Tabletop floor
    dz = d_w[..., 2]
    floor_ok = dz < -1e-6
    t_fl = np.where(floor_ok, (float(floor_z) - o_w[2]) / np.where(floor_ok, dz, -1.0), np.inf)
    fl_hit = floor_ok & (t_fl > 0.04) & (t_fl < t_best)
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (178, 174, 168)

    # AABBs
    for (x0, x1, y0, y1, z0, z1), color, lbl in boxes:
        lid = len(labels)
        labels.append(lbl)
        tmin = np.full((height, width), -np.inf, dtype=np.float64)
        tmax = np.full((height, width), np.inf, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = d_w[..., ax]
            safe_d = np.where(np.abs(d_ax) > 1e-12, d_ax, 1e-12)
            t0 = (b0 - o_w[ax]) / safe_d
            t1 = (b1 - o_w[ax]) / safe_d
            tmin = np.maximum(tmin, np.minimum(t0, t1))
            tmax = np.minimum(tmax, np.maximum(t0, t1))
        ok = (tmax >= np.maximum(tmin, 0.04)) & (tmin < t_best)
        t_best = np.where(ok, np.maximum(tmin, 0.04), t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    # Spheres (for domed fruit / spherical_deep_wrap tests)
    for (sx, sy, sz), rad, color, lbl in spheres:
        lid = len(labels)
        labels.append(lbl)
        oc = o_w - np.array([sx, sy, sz], dtype=np.float64)
        a = np.sum(d_w * d_w, axis=-1)
        b = 2.0 * np.sum(d_w * oc[None, None, :], axis=-1)
        c = float(np.dot(oc, oc) - rad * rad)
        disc = b * b - 4.0 * a * c
        valid = disc >= 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_s = (-b - sq) / np.maximum(2.0 * a, 1e-12)
        ok = valid & (t_s > 0.04) & (t_s < t_best)
        t_best = np.where(ok, t_s, t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    # Hollow or solid vertical cylinders: ((cx, cy), r_in, r_out, z0, z1, color, lbl)
    for (cx_c, cy_c), r_in, r_out, z0, z1, color, lbl in cylinders:
        lid = len(labels)
        labels.append(lbl)
        ox, oy = o_w[0] - cx_c, o_w[1] - cy_c
        dx_r, dy_r, dz_r = d_w[..., 0], d_w[..., 1], d_w[..., 2]
        # Top annular ring z = z1
        top_ok = dz_r < -1e-6
        t_top = np.where(top_ok, (z1 - o_w[2]) / np.where(top_ok, dz_r, -1.0), np.inf)
        px_t = ox + t_top * dx_r
        py_t = oy + t_top * dy_r
        r2_t = px_t * px_t + py_t * py_t
        hit_top = top_ok & (t_top > 0.04) & (t_top < t_best) & (r2_t >= r_in * r_in) & (r2_t <= r_out * r_out)
        t_best = np.where(hit_top, t_top, t_best)
        rgb[hit_top] = color
        hit_id[hit_top] = lid
        # Bottom interior floor (for hollow cylinders at z0 + 0.008)
        if r_in > 1e-4:
            z_fl_c = z0 + 0.008
            t_in = np.where(top_ok, (z_fl_c - o_w[2]) / np.where(top_ok, dz_r, -1.0), np.inf)
            px_i = ox + t_in * dx_r
            py_i = oy + t_in * dy_r
            r2_i = px_i * px_i + py_i * py_i
            hit_in = top_ok & (t_in > 0.04) & (t_in < t_best) & (r2_i <= r_in * r_in)
            t_best = np.where(hit_in, t_in, t_best)
            rgb[hit_in] = (max(0, color[0] - 25), max(0, color[1] - 25), max(0, color[2] - 25))
            hit_id[hit_in] = lid
        # Outer & inner cylindrical walls
        a2 = dx_r * dx_r + dy_r * dy_r
        b2 = 2.0 * (ox * dx_r + oy * dy_r)
        for r_wall in (r_out, r_in):
            if r_wall <= 1e-4:
                continue
            c2 = ox * ox + oy * oy - r_wall * r_wall
            disc = b2 * b2 - 4.0 * a2 * c2
            ok_d = (disc >= 0.0) & (a2 > 1e-12)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sign in (-1.0, 1.0):
                tw = (-b2 + sign * sq) / np.where(ok_d, 2.0 * a2, 1.0)
                zw = o_w[2] + tw * dz_r
                hw = ok_d & (tw > 0.04) & (tw < t_best) & (zw >= z0) & (zw <= z1)
                t_best = np.where(hw, tw, t_best)
                rgb[hw] = color
                hit_id[hw] = lid

    if salt_px:
        rgb[0, 0, 0] = int((salt_px * 37 + 11) % 251)
        rgb[0, 1, 1] = int((salt_px * 53 + 7) % 251)

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        min_depth_m=0.03,
        max_depth_m=2.5,
        mount=mount,
        observation_ns=int(observation_ns),
    )
    return frame, masks


def test_v48_es_wk8_byte_eviction_archived_baselines_fail_closed_and_no_pin_aliasing() -> None:
    """es-wk8 (P1): byte-evicted before_cursor evaluates via archived baselines or fails closed (never RevisionConflict)."""
    # Multi-camera (head + wrist, 180x140x7B ~ 176 KB/frame -> ~353 KB/ingest):
    # Setting max_retained_rgbd_bytes = 2_200_000 evicts older revisions after ~6 ingests (well below max_revisions=32!)
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        bx0, bx1, by0, by1 = 0.14, 0.34, -0.09, 0.09
        wt = 0.015
        slot_walls = [
            ((bx0, bx1, by0, by0 + wt, 0.0, 0.075), (90, 120, 165), "w0"),
            ((bx0, bx1, by1 - wt, by1, 0.0, 0.075), (90, 120, 165), "w1"),
            ((bx0, bx0 + wt, by0 + wt, by1 - wt, 0.0, 0.075), (90, 120, 165), "w2"),
            ((bx1 - wt, bx1, by0 + wt, by1 - wt, 0.0, 0.075), (90, 120, 165), "w3"),
        ]
        coin_outside = ((-0.08, -0.04, -0.02, 0.02, 0.0, 0.036), (230, 185, 55), "coin")
        coin_inside = ((0.22, 0.26, -0.02, 0.02, 0.0, 0.038), (230, 185, 55), "coin")

        sc = client.open_scene("v48_wk8_byte_evict", SceneOpenParams(max_retained_rgbd_revisions=32, max_retained_rgbd_bytes=2_200_000))

        def _two_cam(boxes_arg, ts_ns: int, salt: int):
            f_h, m_h = _render_scene(
                "head",
                cam_pos=(0.12, -0.34, 0.56),
                target=(0.18, 0.0, 0.03),
                boxes=boxes_arg,
                mount="head",
                observation_ns=ts_ns,
                salt_px=salt,
            )
            f_w, _ = _render_scene(
                "wrist",
                cam_pos=(0.24, -0.04, 0.48),
                target=(0.24, 0.0, 0.02),
                boxes=boxes_arg,
                mount="wrist",
                observation_ns=ts_ns,
                salt_px=salt + 100,
            )
            return [f_h, f_w], m_h

        # Step 1: initial empty slot + coin outside; pin rev 1 to also test non-aliasing of later evicted cursors!
        ingest_cfg = IngestConfig(stride=2, enable_clearance_field=False)
        plane_h = PlaneHint.horizontal(0.0)
        fr1, m1 = _two_cam(slot_walls + [coin_outside], 1_000_000, salt=1)
        r1 = sc.writer.ingest_frames(fr1, config=ingest_cfg, plane_hint=plane_h)
        sc.pin_cursor(r1.cursor, label="pin_rev1")
        sc.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="coin_slot",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.075,
                wall_peel_m=0.016,
            )
        )

        # Step 5: pre-place baseline cursor (rev 5) + metadata-only bind cursor sharing step 5's observations!
        pre_place_cur = None
        pre_place_meta_cur = None
        for step in range(2, 6):
            frs, ms = _two_cam(slot_walls + [coin_outside], step * 1_000_000, salt=step)
            res = sc.writer.ingest_frames(frs, config=ingest_cfg, plane_hint=plane_h)
            if step == 5:
                pre_place_cur = res.cursor
                ys_c, xs_c = np.nonzero(ms["coin"])
                bind_res = sc.writer.bind_entity("coin", "head", (int(np.median(xs_c)), int(np.median(ys_c))))
                pre_place_meta_cur = bind_res.cursor
        assert pre_place_cur is not None and pre_place_meta_cur is not None

        # Steps 6..20: 15 more multi-camera ingests -> byte-evicts step 5 well before max_retained_rgbd_revisions=32!
        for step in range(6, 21):
            frs, _ = _two_cam(slot_walls + [coin_outside], step * 1_000_000, salt=step)
            sc.writer.ingest_frames(frs, config=ingest_cfg, plane_hint=plane_h)

        rt = svc._scenes["v48_wk8_byte_evict"].runtime
        ev = svc._scenes["v48_wk8_byte_evict"].evaluator
        stats = rt.rgbd_retention_stats()
        assert stats["evicted_for_bytes"] >= 5, stats
        assert stats["retained_bytes"] <= 2_200_000, stats
        assert stats["archived_region_baselines"] >= 5, stats
        # Confirm step 5 raw RGB-D was truly evicted (and NOT aliased to pinned rev 1!)
        assert ev._resolve_record(pre_place_cur) is None

        # (a1) Before placing coin: verify(RelocationCheck) against evicted pre_place_cur returns honest `not_present` (zero crash!)
        v_empty = sc.queries.verify(
            RelocationCheck(entity_id="coin", region_id="coin_slot", before_cursor=pre_place_cur)
        )
        assert v_empty.status == "not_present", v_empty
        assert v_empty.passed is False
        assert v_empty.metrics["before_cursor_rgbd_evicted"] is True
        assert v_empty.metrics["before_cursor_baseline_source"] == "archived_region_heightfield"

        # (a2) Place coin into `coin_slot`: verify(RelocationCheck) with evicted pre_place_cur & metadata cursor BOTH verify!
        fr_placed, _ = _two_cam(slot_walls + [coin_inside], 25_000_000, salt=25)
        sc.writer.ingest_frames(fr_placed, config=ingest_cfg, plane_hint=plane_h)

        v_ok = sc.queries.verify(
            RelocationCheck(entity_id="coin", region_id="coin_slot", before_cursor=pre_place_cur)
        )
        assert v_ok.status == "verified", v_ok
        assert v_ok.passed is True
        assert v_ok.details["added_volume_cm3"] >= 12.0, v_ok
        assert v_ok.metrics["before_cursor_rgbd_evicted"] is True
        assert v_ok.metrics["before_cursor_baseline_source"] == "archived_region_heightfield"

        v_meta = sc.queries.verify(
            RelocationCheck(entity_id="coin", region_id="coin_slot", before_cursor=pre_place_meta_cur)
        )
        assert v_meta.status == "verified", v_meta
        assert v_meta.passed is True
        assert v_meta.metrics["before_cursor_rgbd_evicted"] is True
        assert v_meta.metrics["before_cursor_baseline_source"] == "archived_region_heightfield"

        lc_res = sc.writer.update_entity(
            "coin",
            RelocateEntity(
                region_id="coin_slot",
                whole_cavity_verify=True,
            ),
            before_cursor=pre_place_cur,
        )
        assert lc_res.data["lifecycle"]["state"] == "relocated_verified", lc_res

        # (b1) Unregistered target_xyz_m with evicted before_cursor -> fail closed `unknown` (NEVER unhandled RevisionConflict!)
        v_unreg = sc.queries.verify(
            RelocationCheck(entity_id="coin", target_xyz_m=(0.24, 0.0, 0.02), before_cursor=pre_place_cur)
        )
        assert v_unreg.status == "unknown", v_unreg
        assert v_unreg.reason == "before_cursor_evicted"
        assert "before_cursor_rgbd" in v_unreg.details["missing_evidence"]
        assert v_unreg.reobservation_hint is not None
        assert v_unreg.metrics["before_cursor_evicted"] is True

        # (b2) Late-registered receptacle AFTER pre_place_cur was already evicted -> fail closed `unknown` (no wrong baseline!)
        sc.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="late_slot",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.075,
                wall_peel_m=0.016,
            )
        )
        v_late = sc.queries.verify(
            RelocationCheck(entity_id="coin", region_id="late_slot", before_cursor=pre_place_cur)
        )
        assert v_late.status == "unknown", v_late
        assert v_late.reason == "before_cursor_evicted"
        assert "before_cursor_rgbd" in v_late.details["missing_evidence"]

        # (c) assess_local_roi_change via changes(..., roi=RoiChangeQuery) on evicted pre_place_cur MUST fail closed & NOT alias pinned rev 1!
        roi_rt = sc.queries.changes(
            before_cursor=pre_place_cur,
            roi=RoiChangeQuery(center_xyz_m=(0.24, 0.0, 0.02), radius_m=0.04),
        )
        assert roi_rt.roi_change is not None, roi_rt
        assert roi_rt.roi_change["status"] == "unavailable", roi_rt
        assert roi_rt.roi_change["reason"] == "evicted_rgbd_views_for_cursor"
        assert "before_cursor_rgbd" in roi_rt.roi_change["missing_evidence"]
        assert roi_rt.roi_change["metrics"]["before_cursor_evicted"] is True

        roi_ev = ev.assess_local_roi_change((0.24, 0.0, 0.02), 0.04, before_cursor=ev._coerce_cursor(pre_place_cur))
        assert roi_ev.decision == "unknown", roi_ev
        assert roi_ev.reason == "before_cursor_evicted"
        assert "before_cursor_rgbd" in roi_ev.missing_evidence

        # (d) Cross-epoch reset cursor STILL enforces RevisionConflict once the new epoch has live observations
        sc.reset(reason="v48_epoch_boundary")
        fr_new, _ = _two_cam(slot_walls + [coin_inside], 30_000_000, salt=30)
        sc.writer.ingest_frames(fr_new, config=ingest_cfg, plane_hint=plane_h)
        with pytest.raises(RevisionConflict):
            sc.queries.verify(
                RelocationCheck(entity_id="coin", target_xyz_m=(0.24, 0.0, 0.02), before_cursor=pre_place_cur)
            )
        with pytest.raises(RevisionConflict):
            sc.queries.changes(
                before_cursor=pre_place_cur,
                roi=RoiChangeQuery(center_xyz_m=(0.24, 0.0, 0.02), radius_m=0.04),
            )
    finally:
        client.close()


def test_lift_evacuation_distinguishes_rgbd_byte_eviction_from_store_eviction() -> None:
    """LiftEvacuationCheck succeeds when retained, fails closed on RGB-D byte eviction, and raises RevisionConflict on Store/epoch eviction."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        block_box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.065), (225, 110, 45), "table_block")
        ref_xyz = (0.0, 0.0, 0.032)
        sc = client.open_scene("lift_evac_eviction_boundaries", SceneOpenParams(max_retained_rgbd_revisions=32, max_retained_rgbd_bytes=1_500_000))
        ingest_cfg = IngestConfig(stride=2, enable_clearance_field=False)
        plane_h = PlaneHint.horizontal(0.0)

        def _two_cam(boxes_arg, ts_ns: int, salt: int):
            f_h, _ = _render_scene(
                "head",
                cam_pos=(0.0, -0.44, 0.56),
                target=(0.0, 0.0, 0.03),
                boxes=boxes_arg,
                mount="head",
                observation_ns=ts_ns,
                salt_px=salt,
            )
            f_w, _ = _render_scene(
                "wrist",
                cam_pos=(0.14, -0.26, 0.48),
                target=(0.0, 0.0, 0.03),
                boxes=boxes_arg,
                mount="wrist",
                observation_ns=ts_ns,
                salt_px=salt + 100,
            )
            return [f_h, f_w]

        # 1. Retained positive control: ingest an initial baseline frame (rev 1, retained as epoch baseline),
        #    then capture before_cursor at rev 2 (block present) and lift away at rev 3 -> observed_free.
        sc.writer.ingest_frames(_two_cam([block_box], 500_000, salt=0), config=ingest_cfg, plane_hint=plane_h)
        r_before = sc.writer.ingest_frames(_two_cam([block_box], 1_000_000, salt=1), config=ingest_cfg, plane_hint=plane_h)
        r_lifted = sc.writer.ingest_frames(_two_cam([], 2_000_000, salt=2), config=ingest_cfg, plane_hint=plane_h)
        v_pos = sc.queries.verify(
            LiftEvacuationCheck(
                reference_point_xyz_m=ref_xyz,
                before_cursor=r_before.cursor,
                after_cursor=r_lifted.cursor,
            )
        )
        assert v_pos.status == "observed_free", v_pos
        assert v_pos.passed is True, v_pos
        assert len(v_pos.details["evacuated_cameras"]) >= 1, v_pos.details

        # 2. RGB-D byte eviction while SceneStore still retains r_before.cursor -> structured fail-closed (no RevisionConflict).
        for step in range(3, 15):
            sc.writer.ingest_frames(
                _two_cam([], step * 1_000_000, salt=step),
                config=ingest_cfg,
                plane_hint=plane_h,
            )
        rt = svc.get_runtime("lift_evac_eviction_boundaries")
        stats = rt.rgbd_retention_stats()
        assert stats["evicted_for_bytes"] >= 1, stats
        assert rt.store.snapshot_at(r_before.cursor) is not None
        with rt._lock:
            assert rt._lookup_rgbd_views_locked(r_before.cursor) is None

        v_byte_evicted = sc.queries.verify(
            LiftEvacuationCheck(
                reference_point_xyz_m=ref_xyz,
                before_cursor=r_before.cursor,
            )
        )
        assert v_byte_evicted.status == "occluded_unknown", v_byte_evicted
        assert v_byte_evicted.passed is False
        assert v_byte_evicted.reason == "evicted_rgbd_views_for_cursor", v_byte_evicted
        assert v_byte_evicted.details["hardware_approval"] is False

        # 3. Same-epoch SceneStore snapshot eviction (> max_retained_snapshots lightweight commits) -> RevisionConflict!
        max_snaps = int(rt.store._max_retained_snapshots)
        for i in range(max_snaps + 5):
            sc.writer.update_robot(
                RobotState(
                    robot_id="default",
                    timestamp_ns=20_000_000 + i * 1_000,
                    clock_id="sim_clock",
                )
            )
        assert rt.store.snapshot_at(r_before.cursor) is None
        with pytest.raises(RevisionConflict):
            sc.queries.verify(
                LiftEvacuationCheck(
                    reference_point_xyz_m=ref_xyz,
                    before_cursor=r_before.cursor,
                )
            )
        with pytest.raises(RevisionConflict):
            sc.queries.changes(
                before_cursor=r_before.cursor,
                roi=RoiChangeQuery(center_xyz_m=ref_xyz, radius_m=0.04),
            )
        with pytest.raises(RevisionConflict):
            rt.assess_local_roi_change(ref_xyz, 0.04, before_cursor=r_before.cursor)
        with pytest.raises(RevisionConflict):
            sc.queries.verify(
                RelocationCheck(
                    entity_id="table_block",
                    target_xyz_m=ref_xyz,
                    before_cursor=r_before.cursor,
                )
            )

        # 4. Cross-epoch reset() -> RevisionConflict even for a cursor that was retained at head prior to reset.
        r_prev_head = sc.writer.ingest_frames(
            _two_cam([block_box], 50_000_000, salt=50),
            config=ingest_cfg,
            plane_hint=plane_h,
        )
        sc.reset(reason="lift_evac_epoch_boundary")
        sc.writer.ingest_frames(
            _two_cam([], 60_000_000, salt=60),
            config=ingest_cfg,
            plane_hint=plane_h,
        )
        with pytest.raises(RevisionConflict):
            sc.queries.verify(
                LiftEvacuationCheck(
                    reference_point_xyz_m=ref_xyz,
                    before_cursor=r_prev_head.cursor,
                )
            )
    finally:
        client.close()



# --- Consolidated from test_cap_physics_contracts.py ---

def test_audit_p0_nonconvex_inset_clock_switch_and_outlier_resilience():
    """Verify exact non-convex polygon inset, clock-switch reset, and outlier-safe workspace clustering."""
    # 1. L-shaped non-convex polygon inset by 0.02 m MUST inset straight edges by 0.02 m (not 0.01 m!)
    l_poly = [
        (0.0, 0.0),
        (0.20, 0.0),
        (0.20, 0.10),
        (0.10, 0.10),
        (0.10, 0.20),
        (0.0, 0.20),
    ]
    inset = _inward_inset_polygon_xy(l_poly, 0.02)
    assert inset is not None and len(inset) == 6
    # Bottom-left 90-deg corner (0, 0) must move to (0.02, 0.02)
    assert abs(inset[0][0] - 0.02) < 1e-4 and abs(inset[0][1] - 0.02) < 1e-4
    # Bottom-right 90-deg corner (0.20, 0) must move to (0.18, 0.02)
    assert abs(inset[1][0] - 0.18) < 1e-4 and abs(inset[1][1] - 0.02) < 1e-4

    # 2. Clock switch from high-epoch clock to lower-valued clock must not pin _last_obs_ns to old clock
    svc, _, scene = open_in_process_scene("clock_switch_scene")
    f_a, _ = render_box_scene_rgbd(
        camera_id="cam0",
        cam_pos=(0.0, -0.5, 0.5),
        target=(0.0, 0.0, 0.0),
        boxes=[],
        clock_id="clock_high",
        observation_ns=9_000_000_000,
    )
    scene.writer.ingest_frames([f_a], plane_hint=PlaneHint.horizontal(0.0))
    f_b, _ = render_box_scene_rgbd(
        camera_id="cam0",
        cam_pos=(0.0, -0.5, 0.5),
        target=(0.0, 0.0, 0.0),
        boxes=[],
        clock_id="clock_low",
        observation_ns=500_000,
    )
    scene.writer.ingest_frames([f_b], plane_hint=PlaneHint.horizontal(0.0))
    rt = svc._scenes["clock_switch_scene"].runtime
    assert rt._last_clock_id == "clock_low"
    assert rt._last_obs_ns == 500_000

    # 3. Distant room-wall outlier must NOT cause EntityStateTracker4D._scan_workspace_clusters to return []
    f_out, _ = render_box_scene_rgbd(
        camera_id="cam0",
        cam_pos=(0.0, -0.55, 0.55),
        target=(0.0, 0.0, 0.03),
        boxes=[{"id": "cube", "bounds": (-0.04, 0.04, -0.04, 0.04, 0.0, 0.08), "rgb": (200, 50, 50)}],
    )
    # Inject a far depth pixel 10 m away on a top-left ray
    d_far = f_out.depth_m.copy()
    d_far[2, 2] = 9.5
    f_out = replace(f_out, depth_m=d_far, max_depth_m=12.0)
    _, _, scene_o = open_in_process_scene("outlier_scene")
    scene_o.writer.ingest_frames(
        [f_out],
        config=IngestConfig(enable_entity_graph=True, enable_tracking=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    vol_views = svc._scenes["clock_switch_scene"].runtime._to_volumetric_views({"cam0": f_out})
    clusters = _scan_workspace_clusters(vol_views, support_z_m=0.0)
    assert len(clusters) >= 1

