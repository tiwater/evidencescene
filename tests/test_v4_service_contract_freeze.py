"""Phase 1 Interface Freeze contract tests for the EvidenceScene v4 Stateful Spatial State Service.

Locks down:
  1. `align_vo_frame` on `SceneQueries` / `SceneService` / `HttpTransport` (SHM & binary).
  2. `reference_poses_xyz_m` persistence + `support_plane_z_m` echo in `ingest_frames` + public `views_metadata`.
  3. `verify_contact` default parity (`0.022 / 0.028`), unified query response envelope (`cursor`,
     `decision`, `reason`, `contract_version`, `protocol_version`), and `entity_affordances["best_proposal"]`.
  4. `CalibratedRGBDFrame` keyword-only safety (prevents rgb/depth positional swap) & top-level
     `PlaneHint` export with explicit `height_z_m` (`offset_m = -height_z_m`).
  5. Bounded milestone cursor pinning (`pin_cursor` / `unpin_cursor` / `pinned_cursors`) across
     `SceneStore`, RGB-D retention pool, and `VolumetricClearanceField`.
  6. `swept_clearance(..., exclude_support_plane_m=...)`, `mark_entity_held(..., effector_pose_se3=...)` +
     `held_obb="auto"`, semantic `bind_entity` <-> Pillar 1 `obj_*` atomic unification, and frozen
     four-plane method inventories & defaults.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest

from evidencescene import (
    CalibratedRGBDFrame,
    EvidenceSceneRuntime,
    PlaneHint,
    SceneClient,
    SceneCursor,
    SceneHTTPServer,
    SceneService,
)
from evidencescene.client import SceneHandle, SceneQueries, SceneViewer, SceneWatcher, SceneWriter
from evidencescene.protocol import PROTOCOL_VERSION, RevisionConflict, SceneCapacityError


def _overhead_scene_frame(
    boxes: list[tuple[tuple[int, int, int, int], float, tuple[int, int, int]]] = (),
    *,
    camera_id: str = "overhead",
    table_z: float = 0.0,
    cam_z: float = 0.60,
    observation_ns: int = 0,
    clock_id: str = "cam",
    pose_source: str = "calibrated_known",
    mount: str = "head",
) -> CalibratedRGBDFrame:
    rgb = np.full((96, 96, 3), 160, dtype=np.uint8)
    depth = np.full((96, 96), float(cam_z - table_z), dtype=np.float32)
    for (v0, v1, u0, u1), height_m, color in boxes:
        rgb[v0:v1, u0:u1] = color
        depth[v0:v1, u0:u1] = float(cam_z - (table_z + height_m))
    K = np.array([[150.0, 0.0, 48.0], [0.0, 150.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, float(cam_z)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        mount=mount,
        sensor_clock_id=clock_id,
        observation_ns=observation_ns,
        pose_source=pose_source,
    )


def test_phase1_signature_and_default_contract_freeze() -> None:
    """Lock down public four-plane method inventories, parameter defaults, and keyword-only frame safety."""
    # 1. CalibratedRGBDFrame forbids positional rgb/depth swap
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    dep = np.ones((16, 16), dtype=np.float32)
    K = np.array([[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    with pytest.raises(TypeError):
        CalibratedRGBDFrame("head", rgb, dep, K, T)  # type: ignore[misc]
    cf = CalibratedRGBDFrame("head", rgb_u8=rgb, depth_m=dep, intrinsics_3x3=K, world_from_camera_4x4=T)
    assert cf.camera_id == "head" and cf.depth_m.shape == (16, 16)

    # 2. PlaneHint top-level export & explicit height_z_m without sign trap
    p1 = PlaneHint(height_z_m=0.82)
    p2 = PlaneHint.horizontal(0.82)
    assert p1.offset_m == pytest.approx(-0.82)
    assert p2.offset_m == pytest.approx(-0.82)
    assert p1.height_z_m == pytest.approx(0.82)
    p3 = PlaneHint(offset_m=-0.75)
    assert p3.height_z_m == pytest.approx(0.75)

    # 3. verify_contact defaults match EvidenceSceneRuntime exactly (0.022 / 0.028)
    rt_sig = inspect.signature(EvidenceSceneRuntime.verify_contact)
    q_sig = inspect.signature(SceneQueries.verify_contact)
    assert q_sig.parameters["surface_tol_m"].default == rt_sig.parameters["surface_tol_m"].default == 0.022
    assert q_sig.parameters["free_margin_m"].default == rt_sig.parameters["free_margin_m"].default == 0.028

    # 4. Frozen four-plane & SceneHandle public API surface
    for name in (
        "ingest_frames",
        "track_step",
        "select_surface_target",
        "bind_entity",
        "register_region",
        "publish_entity_lifecycle",
        "mark_entity_held",
        "mark_entity_released",
        "mark_entity_relocated",
        "register_affordance_anchor",
        "clear_affordance_anchors",
        "register_affordance_prior",
        "register_prismatic_fixture",
        "register_revolute_fixture",
        "pin_cursor",
        "unpin_cursor",
    ):
        assert hasattr(SceneWriter, name), f"Missing SceneWriter.{name}"

    for name in (
        "snapshot",
        "entity_states",
        "entity_lifecycles",
        "entity_track",
        "align_vo_frame",
        "scene_delta",
        "local_roi_change",
        "swept_clearance",
        "tool_tip_clearance",
        "lift_evacuation",
        "bimodal_foreground",
        "precision_feature",
        "mating_alignment",
        "verify_contact",
        "surface_continuity",
        "entity_separation",
        "grasp_retention",
        "region_containment",
        "free_space_in_region",
        "free_space_in_subregion",
        "approach_clearance",
        "grasp_geometry",
        "entity_affordances",
        "discover_prior_candidates",
        "prismatic_articulation",
        "revolute_articulation",
        "assess_spatial_requirements",
        "revalidate_spatial_requirements",
        "evaluate_viewpoints",
        "release_assessment",
    ):
        assert hasattr(SceneQueries, name), f"Missing SceneQueries.{name}"

    for name in ("snapshot", "surfels", "surface_target_view", "views_metadata", "project_active_entities"):
        assert hasattr(SceneViewer, name), f"Missing SceneViewer.{name}"

    for name in ("changes_since", "wait_for_changes", "watch"):
        assert hasattr(SceneWatcher, name), f"Missing SceneWatcher.{name}"

    for name in ("info", "pin_cursor", "unpin_cursor", "pinned_cursors", "reset", "close"):
        assert hasattr(SceneHandle, name), f"Missing SceneHandle.{name}"

    assert "effector_pose_se3" in inspect.signature(SceneWriter.mark_entity_held).parameters
    assert "exclude_support_plane_m" in inspect.signature(SceneQueries.swept_clearance).parameters


@pytest.mark.parametrize("mode", ["in_process", "http_shm", "http_binary"])
def test_phase1_align_vo_envelope_reference_poses_and_best_proposal(mode: str) -> None:
    """Verify align_vo_frame, reference_poses_xyz_m persistence, support_plane_z_m echo, envelope & best_proposal."""
    service = SceneService()
    server: SceneHTTPServer | None = None
    try:
        if mode == "in_process":
            client = SceneClient.in_process(service)
        else:
            server = SceneHTTPServer(service, host="127.0.0.1", port=0)
            server.start_background()
            client = SceneClient.connect(server.url, use_shm=(mode == "http_shm"))

        scene = client.open_scene("freeze_cell", frame_id="world")
        T_ee = np.eye(4, dtype=np.float64)
        T_ee[:3, 3] = [0.05, -0.02, 0.22]

        f0 = _overhead_scene_frame(
            boxes=[((36, 60, 38, 56), 0.06, (210, 55, 45))],
            table_z=0.12,
            cam_z=0.72,
            observation_ns=100,
        )
        r1 = scene.writer.ingest_frames(
            [f0],
            stride=1,
            plane_hint={"height_z_m": 0.12, "owner_id": "tabletop"},
            effector_poses_world={"gripper": T_ee.tolist()},
            enable_entity_graph=True,
            enable_clearance_field=True,
        )
        c1 = SceneCursor.from_any(r1["cursor"])
        assert r1["support_plane_z_m"] == pytest.approx(0.12, abs=1e-4)
        assert r1["reference_poses_xyz_m"]["gripper"] == pytest.approx([0.05, -0.02, 0.22], abs=1e-5)

        # Public viewer.views_metadata exposes retained historical reference poses & supporting observations
        vmeta = scene.viewer.views_metadata(at_cursor=c1)
        assert vmeta["camera_ids"] == ["overhead"]
        assert vmeta["reference_poses_xyz_m"]["gripper"] == pytest.approx([0.05, -0.02, 0.22], abs=1e-5)
        assert vmeta["support_plane_z_m"] == pytest.approx(0.12, abs=1e-4)
        assert "overhead" in vmeta["supporting"]

        # Item 1: align_vo_frame over Local / SHM / Binary + canonical envelope
        vo_known = scene.queries.align_vo_frame(f0, expected_cursor=c1)
        assert vo_known["decision"] == "aligned"
        assert vo_known["method"] == "known_extrinsics"
        assert SceneCursor.from_any(vo_known["cursor"]) == c1
        assert vo_known["protocol_version"] == PROTOCOL_VERSION

        f_blank = _overhead_scene_frame(
            boxes=[],
            table_z=0.12,
            cam_z=0.72,
            observation_ns=150,
            pose_source="unknown",
        )
        vo_abstain = scene.queries.align_vo_frame(f_blank, expected_cursor=c1)
        assert vo_abstain["decision"] == "abstained"
        assert vo_abstain["method"] == "abstained"
        assert "reason" in vo_abstain and vo_abstain["protocol_version"] == PROTOCOL_VERSION

        # Item 6: Semantic bind_entity atomically promotes anonymous obj_0 -> "red_block" (no zombie obj_0!)
        assert "obj_0" in r1["entity_states_3d"]
        bound = scene.writer.bind_entity("red_block", "overhead", (47, 48))
        assert bound["bound"] is not None
        c_bound = SceneCursor.from_any(bound["cursor"])
        states_after_bind = scene.queries.entity_states(expected_cursor=c_bound)
        assert "red_block" in states_after_bind["entity_states_3d"]
        assert "obj_0" not in states_after_bind["entity_states_3d"]

        # Item 3: Unified response envelope & best_proposal on entity_affordances
        aff = scene.queries.entity_affordances("red_block", intent="grasp", expected_cursor=c_bound)
        assert aff["decision"] == "ready"
        assert aff["best_proposal"] is not None
        assert aff["best_proposal"] == aff["proposals"][0]
        assert SceneCursor.from_any(aff["cursor"]) == c_bound
        assert aff["protocol_version"] == PROTOCOL_VERSION
        assert aff["contract_version"] == PROTOCOL_VERSION

        # Unified envelope across tool_tip_clearance, verify_contact, swept_clearance
        tip = scene.queries.tool_tip_clearance([0.0, 0.0, 0.35], expected_cursor=c_bound)
        assert tip["decision"] == tip["state"] == "observed_free"
        assert SceneCursor.from_any(tip["cursor"]) == c_bound
        assert tip["protocol_version"] == PROTOCOL_VERSION
        assert tip["contract_version"] == "tool_tip_clearance.v1"

        contact = scene.queries.verify_contact(
            {"contact_point_xyz_m": [0.0, 0.0, 0.18], "post_stop_state": "sustained_preload"},
            expected_cursor=c_bound,
        )
        assert contact["decision"] == contact["verdict"]
        assert SceneCursor.from_any(contact["cursor"]) == c_bound
        assert contact["protocol_version"] == PROTOCOL_VERSION
        assert contact["contract_version"] == "evidencescene.contact_verification.v1"

        client.close()
    finally:
        if server is not None:
            server.stop()
        else:
            service.shutdown()


def test_phase1_pin_and_unpin_cursor_protects_long_horizon_milestones() -> None:
    """Pinned milestone cursors survive RGB-D/snapshot/clearance eviction across >max_retained revisions."""
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            scene = client.open_scene(
                "long_horizon",
                frame_id="world",
                max_retained_rgbd_revisions=2,
                max_pinned_cursors=2,
            )
            r1 = scene.writer.ingest_frames(
                [_overhead_scene_frame([((36, 60, 38, 56), 0.06, (210, 55, 45))], observation_ns=10)],
                stride=1,
                enable_clearance_field=True,
            )
            c1 = SceneCursor.from_any(r1["cursor"])
            pin1 = scene.pin_cursor(c1, label="pre_grasp")
            assert pin1["pinned"] is True and pin1["pinned_count"] == 1

            # Ingest 5 additional distinct revisions (exceeding max_retained_rgbd_revisions=2)
            cursors: list[SceneCursor] = [c1]
            for i in range(1, 6):
                ri = scene.writer.ingest_frames(
                    [_overhead_scene_frame([((36, 60, 38 + i * 2, 56 + i * 2), 0.06, (210, 55, 45))], observation_ns=10 + i * 10)],
                    stride=1,
                    enable_clearance_field=True,
                )
                cursors.append(SceneCursor.from_any(ri["cursor"]))

            # Unpinned early cursor c2 WAS evicted (fails closed!)
            with pytest.raises(RevisionConflict):
                scene.queries.swept_clearance(
                    waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
                    tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
                    at_cursor=cursors[1],
                )

            # Pinned milestone c1 SURVIVED eviction across Store + RGB-D pool + ClearanceField!
            hist_states = scene.queries.entity_states(at_cursor=c1)
            assert SceneCursor.from_any(hist_states["cursor"]) == c1
            hist_cf = scene.queries.swept_clearance(
                waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
                tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
                at_cursor=c1,
            )
            assert hist_cf["decision"] == "blocked"
            delta = scene.queries.scene_delta(c1, cursors[-1])
            assert delta["entity_deltas"]

            # Bounded pin limit enforced (max_pinned_cursors=2)
            scene.pin_cursor(cursors[-1], label="post_move")
            assert len(scene.pinned_cursors()) == 2
            with pytest.raises(SceneCapacityError):
                scene.pin_cursor(cursors[-2], label="too_many")

            # Unpinning frees slot and clears cleanly on reset
            unp = scene.unpin_cursor(c1)
            assert unp["unpinned"] is True and unp["pinned_count"] == 1
            scene.reset()
            assert scene.pinned_cursors() == []
    finally:
        service.shutdown()


def test_phase1_swept_clearance_exclude_support_plane_and_auto_held_obb() -> None:
    """Verify `exclude_support_plane_m` clears clean near-tabletop descents while preserving obstacle & held-OBB blocks."""
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            scene = client.open_scene("table_clearance", frame_id="world")

            # 1. Empty tabletop at z=0.0; gripper tip descends to z=0.006m (6 mm above tabletop)
            f_empty = _overhead_scene_frame(boxes=[], table_z=0.0, cam_z=0.60, observation_ns=10)
            r_empty = scene.writer.ingest_frames(
                [f_empty],
                stride=1,
                plane_hint=PlaneHint.horizontal(0.0),
                enable_clearance_field=True,
            )
            capsule = {"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.03], "radius_m": 0.008}
            descent_wps = [[0.0, 0.0, 0.12], [0.0, 0.0, 0.006]]

            # Without support-plane exclusion: tabletop voxels block the descent
            v_default = scene.queries.swept_clearance(
                descent_wps,
                capsule,
                expected_cursor=r_empty["cursor"],
            )
            assert v_default["decision"] == "blocked"

            # With exclude_support_plane_m=0.010: bare tabletop voxels are excluded -> CLEAR!
            v_clear = scene.queries.swept_clearance(
                descent_wps,
                capsule,
                exclude_support_plane_m=0.010,
                expected_cursor=r_empty["cursor"],
            )
            assert v_clear["decision"] == "clear"
            assert v_clear["metrics"]["excluded_support_voxel_count"] > 0

            # 2. Place a 6 cm block on the tabletop + a second tall obstacle to the right (+X)
            f_two = _overhead_scene_frame(
                boxes=[
                    ((38, 58, 22, 42), 0.06, (210, 55, 45)),   # left block (will be grasped)
                    ((38, 58, 60, 78), 0.14, (45, 90, 210)),   # right obstacle wall
                ],
                table_z=0.0,
                cam_z=0.60,
                observation_ns=20,
            )
            r_two = scene.writer.ingest_frames(
                [f_two],
                stride=1,
                plane_hint=PlaneHint.horizontal(0.0),
                enable_entity_graph=True,
                enable_clearance_field=True,
            )
            # Even with exclude_support_plane_m=0.010, descending onto the obstacle STILL blocks!
            v_obs = scene.queries.swept_clearance(
                [[0.08, 0.0, 0.20], [0.08, 0.0, 0.08]],
                capsule,
                exclude_support_plane_m=0.010,
                expected_cursor=r_two["cursor"],
            )
            assert v_obs["decision"] == "blocked"

            # 3. Bind left block as semantic "held_cube", mark held with effector_pose_se3, and test held_obb="auto"
            bound = scene.writer.bind_entity("held_cube", "overhead", (32, 48))
            assert bound["bound"] is not None
            held_xyz = bound["bound"]["world_xyz_m"]
            # Gripper grasps from slightly above the left block's top center (creating a downward lever arm)
            T_ee = np.eye(4, dtype=np.float64)
            T_ee[:3, 3] = [held_xyz[0], held_xyz[1], held_xyz[2] + 0.02]
            held_rec = scene.writer.mark_entity_held(
                "held_cube",
                effector_id="panda_hand",
                effector_pose_se3=T_ee.tolist(),
            )
            assert "held_obb_tool_local" in held_rec["lifecycle"]["metrics"]

            # Sweep gripper high above the right obstacle (gripper itself clears z=0.17,
            # but carried held_cube hanging below tool hits the 0.14m obstacle!)
            T_start = T_ee.copy()
            T_mid = np.eye(4, dtype=np.float64)
            T_mid[:3, 3] = [held_xyz[0], held_xyz[1], 0.17]
            T_end = np.eye(4, dtype=np.float64)
            T_end[:3, 3] = [0.08, 0.0, 0.17]
            v_auto_held = scene.queries.swept_clearance(
                [T_start.tolist(), T_mid.tolist(), T_end.tolist()],
                {"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.02], "radius_m": 0.008},
                held_obb="auto",
                exclude_support_plane_m=0.010,
            )
            assert v_auto_held["metrics"]["auto_held_obb_entity_id"] == "held_cube"
            assert v_auto_held["decision"] == "blocked"
    finally:
        service.shutdown()
