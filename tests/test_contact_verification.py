"""Unit and failure-mode tests for read-only cross-modal contact verification (`v3.5.0`)."""

from __future__ import annotations

import numpy as np
import pytest

from evidencescene.contact_verification import (
    CONTACT_VERIFICATION_CONTRACT_VERSION,
    CalibratedDepthRayView,
    ContactObservationInput,
    verify_contact_against_evaluator,
    verify_contact_against_snapshot,
)
from evidencescene.spatial_relations import CalibratedCameraObservation, SpatialRelationEvaluator
from evidencescene.spatial_runtime import EntityObservationHint, EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import RevisionConflict, SceneCursor


def _make_overhead_rgbd_frame(*, include_box: bool = True, occluder: bool = False) -> RGBDFrameInput:
    h, w = 120, 160
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera at (0.30, 0.00, 0.70) looking straight down (-Z world = +Z camera, +X_cam = +Y_world, +Y_cam = +X_world)
    T_wc = np.array(
        [
            [0.0, 1.0, 0.0, 0.30],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.70],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    rgb = np.full((h, w, 3), 150, dtype=np.uint8)
    depth = np.full((h, w), 0.70, dtype=np.float32)  # flat z = 0.0 tabletop

    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    if include_box:
        # Elevated 6 cm tall box centered at world (0.30, 0.00), z_top = 0.06 -> depth = 0.64
        box_m = (np.abs(vv - 60) <= 10) & (np.abs(uu - 80) <= 10)
        depth[box_m] = 0.64
        rgb[box_m] = np.array([210, 80, 60], dtype=np.uint8)
    if occluder:
        # High occluder canopy at z = 0.25 -> depth = 0.45 over region y in [0.08, 0.16]
        occ_m = (np.abs(vv - 60) <= 12) & (uu >= 102) & (uu <= 125)
        depth[occ_m] = 0.45
        rgb[occ_m] = np.array([40, 40, 40], dtype=np.uint8)

    return RGBDFrameInput(
        camera_id="overhead",
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
    )


def test_runtime_expected_surface_vs_free_space_contradiction_vs_occlusion() -> None:
    rt = EvidenceSceneRuntime("ws_contact", voxel_size_m=0.006)
    frame = _make_overhead_rgbd_frame(include_box=True, occluder=True)
    box_pose = np.eye(4, dtype=np.float64)
    box_pose[:3, 3] = [0.30, 0.00, 0.03]
    snap_info = rt.ingest_rgbd_bundle(
        [frame],
        clock_id="sim-clock",
        observation_ns=100_000_000,
        evidence_source="simulator",
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        entity_hints=[EntityObservationHint(entity_id="target_block", scene_from_entity_4x4=box_pose)],
    )
    cursor = snap_info["cursor"]

    # 1. Genuine downward contact onto `target_block` top surface at z = 0.06 m
    hit = rt.verify_contact_event(
        {
            "contact_point_xyz_m": [0.30, 0.00, 0.061],
            "post_stop_state": "sustained_preload",
            "setpoint_lag_xyz_m": [0.0, 0.0, -0.004],
            "clipped_axes": ["z"],
            "expected_target_id": "target_block",
            "evidence_source": "simulator",
        },
        expected_cursor=cursor,
    )
    assert hit["contract_version"] == CONTACT_VERIFICATION_CONTRACT_VERSION
    assert hit["verdict"] == "expected_surface_contact"
    assert hit["consistent"] is True
    assert hit["observability"] == "observed_surface"
    assert hit["nearest_entity_id"] == "target_block"
    assert hit["normal_opposition_cos"] is not None and hit["normal_opposition_cos"] > 0.85
    assert hit["hardware_approval"] is False
    assert hit["evidence_source"] == "simulator"

    # 2. Contradiction: host reports `sustained_preload` in mid-air at z = 0.22 m where camera sees free space down to z = 0.06
    contradiction = rt.verify_contact_event(
        {
            "contact_point_xyz_m": [0.30, 0.00, 0.22],
            "post_stop_state": "sustained_preload",
            "setpoint_lag_xyz_m": [0.0, 0.0, -0.012],
            "clipped_axes": ["z"],
        }
    )
    assert contradiction["verdict"] == "unexpected_free_space_obstruction"
    assert contradiction["consistent"] is False
    assert contradiction["observability"] == "observed_free"
    assert contradiction["ray_free_contradiction"] is True
    assert "overhead" in contradiction["corroborating_cameras"]

    # 3. Occluded contact underneath the z = 0.25 canopy (world y ~ 0.12, z = 0.08): must NOT fabricate surface!
    occluded = rt.verify_contact_event(
        {
            "contact_point_xyz_m": [0.30, 0.12, 0.08],
            "post_stop_state": "unloaded_kissing",
            "setpoint_lag_xyz_m": [0.003, 0.0, 0.0],
        }
    )
    assert occluded["verdict"] == "unobserved_occlusion_contact"
    assert occluded["consistent"] is None
    assert occluded["observability"] == "unknown"
    assert occluded["ray_free_contradiction"] is False

    # 4. `contact_lost` transition when surface yielded / separated
    yielded = rt.verify_contact_event(
        ContactObservationInput(
            contact_point_xyz_m=(0.30, -0.10, 0.12),
            post_stop_state="contact_lost",
            evidence_source="simulator",
        )
    )
    assert yielded["verdict"] == "surface_yielded_or_separated"
    assert yielded["recommended_action"] == "reobserve_scene"

    # 5. Unreported surface penetration (`free_space` reported 5 cm below measured tabletop z=0.0!)
    penetrated = rt.verify_contact_event(
        {
            "contact_point_xyz_m": [0.30, -0.10, -0.05],
            "post_stop_state": "free_space",
        }
    )
    assert penetrated["verdict"] == "unreported_surface_penetration_or_stale_map"
    assert penetrated["consistent"] is False


def test_stale_cursor_rejection_and_reset_isolation() -> None:
    rt = EvidenceSceneRuntime("ws_reset_iso", voxel_size_m=0.006)
    frame = _make_overhead_rgbd_frame(include_box=False, occluder=False)
    snap1 = rt.ingest_rgbd_bundle(
        [frame],
        clock_id="sim-clock",
        observation_ns=50_000_000,
        evidence_source="simulator",
        stride=1,
    )
    stale_cursor = snap1["cursor"]
    rt.reset(reason="episode_boundary")

    # Querying with pre-reset cursor must fail closed with RevisionConflict
    with pytest.raises(RevisionConflict):
        rt.verify_contact_event(
            {"contact_point_xyz_m": [0.30, 0.00, 0.0], "post_stop_state": "sustained_preload"},
            expected_cursor=stale_cursor,
        )

    # After reset and before any new observation, _last_ray_views and SceneStore are empty -> observability="unknown"
    fresh = rt.verify_contact_event(
        {"contact_point_xyz_m": [0.30, 0.00, 0.0], "post_stop_state": "sustained_preload"}
    )
    assert fresh["verdict"] == "unobserved_occlusion_contact"
    assert fresh["observability"] == "unknown"


def test_spatial_relation_evaluator_contact_verification_adapter() -> None:
    evaluator = SpatialRelationEvaluator("eval_contact_ws")
    h, w = 80, 80
    K = np.array([[120.0, 0.0, 40.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # OpenCV camera at (0, 0, 0.6) with R = diag(1, -1, -1) -> quat (x=1, y=0, z=0, w=0) -> wxyz=(0, 1, 0, 0)
    obs = CalibratedCameraObservation(
        camera_id="cam0",
        observation_id="obs_1",
        rgb=np.full((h, w, 3), 128, dtype=np.uint8),
        depth_m=np.full((h, w), 0.60, dtype=np.float64),
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.0, 0.60),
        camera_quaternion_wxyz=(0.0, 1.0, 0.0, 0.0),
        sensor_clock_id="clk",
        observation_ns=1_000,
        camera_convention="opencv",
    )
    evaluator.register_baseline({"cam0": obs})

    res_surf = verify_contact_against_evaluator(
        evaluator,
        {"contact_point_xyz_m": [0.0, 0.0, 0.005], "post_stop_state": "sustained_preload", "evidence_source": "fixture"},
    )
    assert res_surf.verdict == "expected_surface_contact"
    assert res_surf.evidence_source == "fixture"

    res_free = verify_contact_against_evaluator(
        evaluator,
        {"contact_point_xyz_m": [0.0, 0.0, 0.25], "post_stop_state": "hard_guard_aborted", "evidence_source": "fixture"},
    )
    assert res_free.verdict == "unexpected_free_space_obstruction"
    assert res_free.ray_free_contradiction is True
    with pytest.raises(RevisionConflict):
        verify_contact_against_evaluator(
            evaluator,
            {"contact_point_xyz_m": [0.0, 0.0, 0.005], "post_stop_state": "sustained_preload"},
            expected_cursor=SceneCursor("eval_contact_ws", epoch=99, revision=1),
        )


def test_opengl_camera_convention_contact_verification() -> None:
    """OpenGL cameras (-Z forward, +Y up, LIBERO/MuJoCo default) must project into positive depth."""
    evaluator = SpatialRelationEvaluator("eval_opengl_ws")
    h, w = 80, 80
    K = np.array([[120.0, 0.0, 40.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Identity rotation in OpenGL (+X right, +Y up, -Z forward) looks straight down (-Z world) from z=0.60
    obs_top = CalibratedCameraObservation(
        camera_id="gl_overhead",
        observation_id="obs_gl_1",
        rgb=np.full((h, w, 3), 140, dtype=np.uint8),
        depth_m=np.full((h, w), 0.60, dtype=np.float64),
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.0, 0.60),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_clock_id="clk",
        observation_ns=2_000,
        camera_convention="opengl",
    )
    evaluator.register_baseline({"gl_overhead": obs_top})

    res_hit = verify_contact_against_evaluator(
        evaluator,
        {"contact_point_xyz_m": [0.0, 0.0, 0.004], "post_stop_state": "sustained_preload", "evidence_source": "fixture"},
    )
    assert res_hit.verdict == "expected_surface_contact"
    assert res_hit.observability == "observed_surface"
    assert "gl_overhead" in res_hit.corroborating_cameras

    res_air = verify_contact_against_evaluator(
        evaluator,
        {"contact_point_xyz_m": [0.0, 0.0, 0.25], "post_stop_state": "sustained_preload", "evidence_source": "fixture"},
    )
    assert res_air.verdict == "unexpected_free_space_obstruction"
    assert res_air.observability == "observed_free"
    assert res_air.ray_free_contradiction is True
    assert "gl_overhead" in res_air.corroborating_cameras


def test_valid_mask_excludes_robot_self_occlusion_pixels() -> None:
    """Masked self-occlusion pixels (e.g., robot gripper in wrist cam) must not fabricate `observed_surface`."""
    evaluator = SpatialRelationEvaluator("eval_valid_mask_ws")
    h, w = 80, 80
    K = np.array([[120.0, 0.0, 40.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth = np.full((h, w), 0.60, dtype=np.float64)
    valid_mask = np.ones((h, w), dtype=bool)
    # Simulate robot gripper fingers occluding the center patch at z=0.20 (depth=0.40) and masked out
    depth[30:50, 30:50] = 0.40
    valid_mask[30:50, 30:50] = False

    obs = CalibratedCameraObservation(
        camera_id="wrist_cam",
        observation_id="obs_mask_1",
        rgb=np.full((h, w, 3), 120, dtype=np.uint8),
        depth_m=depth,
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.0, 0.60),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_clock_id="clk",
        observation_ns=3_000,
        camera_convention="opengl",
        valid_mask=valid_mask,
    )
    evaluator.register_baseline({"wrist_cam": obs})

    # Contact at z=0.20 coincides with masked-out gripper depth (0.40 m), so camera has NO valid observation there
    res = verify_contact_against_evaluator(
        evaluator,
        {"contact_point_xyz_m": [0.0, 0.0, 0.20], "post_stop_state": "sustained_preload", "evidence_source": "fixture"},
    )
    assert res.verdict == "unobserved_occlusion_contact"
    assert res.consistent is None
    assert res.observability == "unknown"
    assert res.ray_free_contradiction is False


def test_stale_snapshot_surface_overridden_by_live_observed_free_ray() -> None:
    """Live depth ray seeing free space through a contact point must override a stale surface in the snapshot."""
    rt = EvidenceSceneRuntime("ws_stale_override", voxel_size_m=0.006)
    frame_with_box = _make_overhead_rgbd_frame(include_box=True, occluder=False)
    box_pose = np.eye(4, dtype=np.float64)
    box_pose[:3, 3] = [0.30, 0.00, 0.03]
    rt.ingest_rgbd_bundle(
        [frame_with_box],
        clock_id="sim-clock",
        observation_ns=100_000_000,
        evidence_source="simulator",
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        entity_hints=[EntityObservationHint(entity_id="target_block", scene_from_entity_4x4=box_pose)],
    )
    stale_snapshot = rt.store.snapshot()

    # Now the box was moved away: live depth ray sees flat tabletop at z=0.0 (depth=0.70), so z=0.061 is free space!
    frame_empty = _make_overhead_rgbd_frame(include_box=False, occluder=False)
    live_ray = CalibratedDepthRayView(
        camera_id="overhead_live",
        depth_m=frame_empty.depth_m,
        intrinsics_3x3=frame_empty.intrinsics_3x3,
        world_from_camera_4x4=frame_empty.world_from_camera_4x4,
    )
    res = verify_contact_against_snapshot(
        stale_snapshot,
        {
            "contact_point_xyz_m": [0.30, 0.00, 0.061],
            "post_stop_state": "sustained_preload",
            "setpoint_lag_xyz_m": [0.0, 0.0, -0.005],
            "expected_target_id": "target_block",
            "evidence_source": "simulator",
        },
        ray_views=[live_ray],
    )
    assert res.verdict == "unexpected_free_space_obstruction"
    assert res.consistent is False
    assert res.observability == "observed_free"
    assert res.ray_free_contradiction is True
    assert "overhead_live" in res.corroborating_cameras


def test_direction_inconsistent_contact_rejected() -> None:
    """Active contact pushing away from the camera-oriented outward surface normal must be flagged inconsistent."""
    rt = EvidenceSceneRuntime("ws_dir_check", voxel_size_m=0.006)
    frame = _make_overhead_rgbd_frame(include_box=True, occluder=False)
    box_pose = np.eye(4, dtype=np.float64)
    box_pose[:3, 3] = [0.30, 0.00, 0.03]
    rt.ingest_rgbd_bundle(
        [frame],
        clock_id="sim-clock",
        observation_ns=100_000_000,
        evidence_source="simulator",
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        entity_hints=[EntityObservationHint(entity_id="target_block", scene_from_entity_4x4=box_pose)],
    )

    # Top of target_block has outward normal +Z; pushing +Z (upward/away from surface) is direction-inconsistent
    res_bad_dir = rt.verify_contact_event(
        {
            "contact_point_xyz_m": [0.30, 0.00, 0.061],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [0.0, 0.0, 1.0],
            "expected_target_id": "target_block",
            "evidence_source": "simulator",
        }
    )
    assert res_bad_dir["verdict"] == "direction_inconsistent_contact"
    assert res_bad_dir["consistent"] is False
    assert res_bad_dir["observability"] == "observed_surface"
    assert res_bad_dir["normal_opposition_cos"] is not None and res_bad_dir["normal_opposition_cos"] < -0.85
    assert res_bad_dir["recommended_action"] == "verify_contact_frame_and_force_direction"


def test_multi_view_ray_conflict_surfaces_explicit_inconsistency() -> None:
    """When one view claims surface hit and another view sees free space through the point, never return consistent=True."""
    evaluator = SpatialRelationEvaluator("eval_mv_conflict_ws")
    h, w = 80, 80
    K = np.array([[120.0, 0.0, 40.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # cam_a has a spurious depth hit at z=0.20 (depth=0.40); cam_b cleanly sees all the way to z=0.0 (depth=0.60)
    obs_a = CalibratedCameraObservation(
        camera_id="cam_a",
        observation_id="obs_a",
        rgb=np.full((h, w, 3), 130, dtype=np.uint8),
        depth_m=np.full((h, w), 0.40, dtype=np.float64),
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.0, 0.60),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_clock_id="clk",
        observation_ns=5_000,
        camera_convention="opengl",
    )
    obs_b = CalibratedCameraObservation(
        camera_id="cam_b",
        observation_id="obs_b",
        rgb=np.full((h, w, 3), 130, dtype=np.uint8),
        depth_m=np.full((h, w), 0.60, dtype=np.float64),
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.02, 0.60),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_clock_id="clk",
        observation_ns=5_000,
        camera_convention="opengl",
    )
    evaluator.register_baseline({"cam_a": obs_a, "cam_b": obs_b})

    res = verify_contact_against_evaluator(
        evaluator,
        {"contact_point_xyz_m": [0.0, 0.0, 0.20], "post_stop_state": "sustained_preload", "evidence_source": "fixture"},
    )
    assert res.verdict == "multi_view_ray_conflict"
    assert res.consistent is False
    assert res.observability == "multi_view_conflict"
    assert res.ray_free_contradiction is True
    assert set(res.corroborating_cameras) == {"cam_a", "cam_b"}
    assert res.recommended_action != "proceed_compliant_stage"


def test_overhead_camera_3d_entity_side_wall_normal_not_inverted() -> None:
    """Pushing horizontally into a 3D block's +X side wall under an overhead camera at x=0.30 must orient normal +X outward."""
    from evidencescene.spatial_state import (
        GeometryRef,
        ObjectSurface,
        PoseTangent,
        SceneStore,
    )
    from evidencescene.observability.factor_graph_observability import evaluate_schur_observability_gate

    store = SceneStore("ws_side_wall")
    snap = store.snapshot()
    # Build a 3D box surface (`x in [0.27, 0.33], y in [-0.03, 0.03], z in [0.01, 0.06]`) with top + +X side wall points
    ys = np.linspace(-0.025, 0.025, 7)
    xs_top = np.linspace(0.27, 0.33, 7)
    top_pts = np.array([[x, y, 0.06] for x in xs_top for y in ys], dtype=np.float64)
    zs_side = np.linspace(0.015, 0.055, 6)
    side_pts = np.array([[0.33, y, z] for y in ys for z in zs_side], dtype=np.float64)
    all_pts = np.vstack([top_pts, side_pts])

    geom = ObjectSurface.from_points(
        "cube_3d",
        GeometryRef("test", 1, 1),
        ("obs_1",),
        all_pts,
        np.ones((len(all_pts),), dtype=np.int64),
    )
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    snap = store.publish_pose(
        snap.cursor,
        "cube_3d",
        np.eye(4, dtype=np.float64),
        frame_id=snap.frame_id,
        gate=gate,
        source_id="rgbd",
        observation_id="obs_1",
        sensor_clock_id="clk",
        observation_ns=1_000,
        geometry=geom,
        tangent=PoseTangent("entity_from_scene", "right"),
    )

    # Overhead camera centered at (0.30, 0.00, 0.70): `to_cam` from side point (0.33, 0.00, 0.03) has negative X (-0.03)!
    T_wc = np.array(
        [
            [0.0, 1.0, 0.0, 0.30],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.70],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dep = np.full((120, 160), 0.70, dtype=np.float32)
    # Project box top at z=0.06 -> depth=0.64 so overhead ray doesn't claim free space through x=0.33
    dep[50:72, 70:90] = 0.64
    overhead_ray = CalibratedDepthRayView(
        camera_id="overhead",
        depth_m=dep,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
    )

    # 1. Valid inward push (-X) into the +X side wall at (0.331, 0.00, 0.035)
    valid_side = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.331, 0.00, 0.035],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [-1.0, 0.0, 0.0],
            "expected_target_id": "cube_3d",
            "evidence_source": "simulator",
        },
        ray_views=[overhead_ray],
    )
    assert valid_side.verdict == "expected_surface_contact"
    assert valid_side.consistent is True
    assert valid_side.estimated_surface_normal_xyz is not None
    assert valid_side.estimated_surface_normal_xyz[0] > 0.95
    assert valid_side.normal_opposition_cos is not None and valid_side.normal_opposition_cos > 0.95

    # 2. Invalid outward pull (+X) away from the +X side wall must still be rejected!
    invalid_side = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.331, 0.00, 0.035],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [1.0, 0.0, 0.0],
            "expected_target_id": "cube_3d",
            "evidence_source": "simulator",
        },
        ray_views=[overhead_ray],
    )
    assert invalid_side.verdict == "direction_inconsistent_contact"
    assert invalid_side.consistent is False


def test_concave_container_floor_normal_uses_observing_surface_camera() -> None:
    """Downward contact on the inside bottom of a concave bowl/drawer must orient normal +Z via observing camera."""
    from evidencescene.observability.factor_graph_observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import GeometryRef, ObjectSurface, PoseTangent, SceneStore

    store = SceneStore("ws_concave_bowl")
    snap = store.snapshot()
    # Flat inner floor at z=0.01 (r <= 0.042) plus raised cylindrical rim/walls up to z=0.07
    xs = np.linspace(-0.04, 0.04, 7)
    floor_pts = np.array([[0.30 + x, y, 0.01] for x in xs for y in xs if x * x + y * y <= 0.042**2], dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    zs = np.linspace(0.015, 0.07, 10)
    wall_pts = np.array(
        [[0.30 + 0.05 * np.cos(t), 0.05 * np.sin(t), z] for t in thetas for z in zs],
        dtype=np.float64,
    )
    all_pts = np.vstack([floor_pts, wall_pts])
    geom = ObjectSurface.from_points(
        "bowl",
        GeometryRef("test", 1, 1),
        ("obs_1",),
        all_pts,
        np.ones((len(all_pts),), dtype=np.int64),
    )
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    snap = store.publish_pose(
        snap.cursor,
        "bowl",
        np.eye(4, dtype=np.float64),
        frame_id=snap.frame_id,
        gate=gate,
        source_id="rgbd",
        observation_id="obs_1",
        sensor_clock_id="clk",
        observation_ns=1_000,
        geometry=geom,
        tangent=PoseTangent("entity_from_scene", "right"),
    )

    T_wc = np.array(
        [
            [0.0, 1.0, 0.0, 0.30],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.70],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dep = np.full((120, 160), 0.69, dtype=np.float32)  # overhead camera directly observes floor at z=0.01
    overhead_ray = CalibratedDepthRayView(
        camera_id="overhead",
        depth_m=dep,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
    )

    # 1. Valid downward placement (-Z) onto bowl inner bottom
    valid_drop = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.30, 0.00, 0.011],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [0.0, 0.0, -1.0],
            "expected_target_id": "bowl",
            "evidence_source": "simulator",
        },
        ray_views=[overhead_ray],
    )
    assert valid_drop.verdict == "expected_surface_contact"
    assert valid_drop.consistent is True
    assert valid_drop.estimated_surface_normal_xyz is not None
    assert valid_drop.estimated_surface_normal_xyz[2] > 0.95
    assert valid_drop.normal_opposition_cos is not None and valid_drop.normal_opposition_cos > 0.95

    # 2. Invalid upward pull (+Z) away from bowl inner bottom is still rejected
    invalid_pull = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.30, 0.00, 0.011],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [0.0, 0.0, 1.0],
            "expected_target_id": "bowl",
            "evidence_source": "simulator",
        },
        ray_views=[overhead_ray],
    )
    assert invalid_pull.verdict == "direction_inconsistent_contact"
    assert invalid_pull.consistent is False


def test_occluded_camera_does_not_force_thin_wall_normal_inversion() -> None:
    """An occluded camera that cannot see a single-sided wall must not disambiguate its normal and falsely reject contact."""
    from evidencescene.observability.factor_graph_observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import GeometryRef, ObjectSurface, PoseTangent, SceneStore

    store = SceneStore("ws_occluded_sheet")
    snap = store.snapshot()
    ys = np.linspace(-0.03, 0.03, 7)
    zs = np.linspace(0.01, 0.07, 7)
    sheet = np.array([[0.33, y, z] for y in ys for z in zs], dtype=np.float64)
    geom = ObjectSurface.from_points(
        "thin_wall",
        GeometryRef("test", 1, 1),
        ("obs_1",),
        sheet,
        np.ones((len(sheet),), dtype=np.int64),
    )
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    snap = store.publish_pose(
        snap.cursor,
        "thin_wall",
        np.eye(4, dtype=np.float64),
        frame_id=snap.frame_id,
        gate=gate,
        source_id="rgbd",
        observation_id="obs_1",
        sensor_clock_id="clk",
        observation_ns=1_000,
        geometry=geom,
        tangent=PoseTangent("entity_from_scene", "right"),
    )

    # Camera at x=0.0 looking +X, occluded by a foreground obstacle at x=0.15 (depth=0.15 < 0.33)
    T_wc = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.04],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dep = np.full((120, 160), 0.15, dtype=np.float32)
    occluded_ray = CalibratedDepthRayView(
        camera_id="cam_occluded",
        depth_m=dep,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
    )

    res = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.331, 0.00, 0.04],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [-1.0, 0.0, 0.0],
            "expected_target_id": "thin_wall",
            "evidence_source": "simulator",
        },
        ray_views=[occluded_ray],
    )
    assert res.verdict == "expected_surface_contact"
    assert res.consistent is True
    assert res.normal_opposition_cos is not None and res.normal_opposition_cos > 0.95


def test_evaluator_ray_patch_normal_enforces_direction_check() -> None:
    """`verify_contact_against_evaluator` (no SceneStore entity_poses) must still orient normal via live depth patch."""
    evaluator = SpatialRelationEvaluator("eval_ray_normal_ws")
    h, w = 80, 80
    K = np.array([[120.0, 0.0, 40.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    obs = CalibratedCameraObservation(
        camera_id="gl_top",
        observation_id="obs_rn_1",
        rgb=np.full((h, w, 3), 135, dtype=np.uint8),
        depth_m=np.full((h, w), 0.60, dtype=np.float64),
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.0, 0.60),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_clock_id="clk",
        observation_ns=6_000,
        camera_convention="opengl",
    )
    evaluator.register_baseline({"gl_top": obs})

    down = verify_contact_against_evaluator(
        evaluator,
        {
            "contact_point_xyz_m": [0.0, 0.0, 0.003],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [0.0, 0.0, -1.0],
            "evidence_source": "fixture",
        },
    )
    assert down.verdict == "expected_surface_contact"
    assert down.consistent is True
    assert down.estimated_surface_normal_xyz is not None and down.estimated_surface_normal_xyz[2] > 0.95
    assert down.normal_opposition_cos is not None and down.normal_opposition_cos > 0.95

    up = verify_contact_against_evaluator(
        evaluator,
        {
            "contact_point_xyz_m": [0.0, 0.0, 0.003],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [0.0, 0.0, 1.0],
            "evidence_source": "fixture",
        },
    )
    assert up.verdict == "direction_inconsistent_contact"
    assert up.consistent is False
    assert up.normal_opposition_cos is not None and up.normal_opposition_cos < -0.95


def test_unmeshed_live_obstacle_uses_ray_patch_normal_not_distant_tabletop() -> None:
    """When a live depth ray hits a new vertical obstacle far from snapshot surfaces, use the live ray patch normal."""
    rt = EvidenceSceneRuntime("ws_live_obstacle", voxel_size_m=0.006)
    frame_tbl = _make_overhead_rgbd_frame(include_box=False, occluder=False)
    rt.ingest_rgbd_bundle(
        [frame_tbl],
        clock_id="sim-clock",
        observation_ns=100_000_000,
        evidence_source="simulator",
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
    )
    snap = rt.store.snapshot()

    # Live front camera at (0.0, 0.0, 0.15) looking +X sees a vertical wall at x=0.30 (depth=0.30, outward normal -X)
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_front = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.15],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    front_ray = CalibratedDepthRayView(
        camera_id="front_live",
        depth_m=np.full((120, 160), 0.30, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T_front,
    )

    # Pushing +X into the vertical wall (outward normal -X) -> expected_surface_contact
    push_in = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.299, 0.0, 0.15],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [1.0, 0.0, 0.0],
            "evidence_source": "simulator",
        },
        ray_views=[front_ray],
    )
    assert push_in.verdict == "expected_surface_contact"
    assert push_in.consistent is True
    assert push_in.estimated_surface_normal_xyz is not None and push_in.estimated_surface_normal_xyz[0] < -0.95
    assert push_in.normal_opposition_cos is not None and push_in.normal_opposition_cos > 0.95

    # Pulling -X away from the vertical wall -> direction_inconsistent_contact
    pull_out = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.299, 0.0, 0.15],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [-1.0, 0.0, 0.0],
            "evidence_source": "simulator",
        },
        ray_views=[front_ray],
    )
    assert pull_out.verdict == "direction_inconsistent_contact"
    assert pull_out.consistent is False


def test_elevated_thin_feature_abstains_instead_of_borrowing_distant_tabletop_normal() -> None:
    """When live ray hits a thin elevated peg far from tabletop and ray-patch normal abstains, never borrow tabletop normal."""
    rt = EvidenceSceneRuntime("ws_thin_peg", voxel_size_m=0.006)
    frame_tbl = _make_overhead_rgbd_frame(include_box=False, occluder=False)
    rt.ingest_rgbd_bundle(
        [frame_tbl],
        clock_id="sim-clock",
        observation_ns=100_000_000,
        evidence_source="simulator",
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
    )
    snap = rt.store.snapshot()

    # Live front camera sees a thin 1-pixel-wide elevated peg at x=0.30, z=0.15 (background at 1.20 m)
    K = np.array([[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_front = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.15],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dep = np.full((120, 160), 1.20, dtype=np.float32)
    # 5-pixel cross at u=80, v=60: 3x3 median is 0.30 (`observed_surface`), while 7x7 has only 5 pixels (<6 -> abstains)
    dep[59:62, 80] = 0.30
    dep[60, 79] = 0.30
    dep[60, 81] = 0.30
    peg_ray = CalibratedDepthRayView(
        camera_id="front_peg",
        depth_m=dep,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_front,
    )

    # Pushing upward (+Z) against the elevated thin peg must NOT borrow the distant tabletop's (0, 0, +1) normal!
    res = verify_contact_against_snapshot(
        snap,
        {
            "contact_point_xyz_m": [0.30, 0.0, 0.15],
            "post_stop_state": "sustained_preload",
            "push_direction_xyz": [0.0, 0.0, 1.0],
            "evidence_source": "simulator",
        },
        ray_views=[peg_ray],
    )
    assert res.verdict == "expected_surface_contact"
    assert res.consistent is True
    assert res.observability == "observed_surface"
    assert res.estimated_surface_normal_xyz is None
    assert res.normal_opposition_cos is None
