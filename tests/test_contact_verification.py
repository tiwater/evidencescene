"""Unit and failure-mode tests for read-only cross-modal contact verification (`v3.5.0`)."""

from __future__ import annotations

import numpy as np
import pytest

from evidencescene.contact_verification import (
    CONTACT_VERIFICATION_CONTRACT_VERSION,
    ContactObservationInput,
    verify_contact_against_evaluator,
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
    # Camera at (0, 0, 0.6) with R = diag(1, -1, -1) -> quat (x=1, y=0, z=0, w=0) -> wxyz=(0, 1, 0, 0)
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
