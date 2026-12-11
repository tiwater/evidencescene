"""Targeted regression tests for Round-2 deep self-review hardening across Waves 1-5."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evidencescene.affordance import (
    AffordanceAnalyzer,
    AffordanceProposal,
    ObjectAffordanceSpec,
    check_prior_consistency,
    detect_hollow_rim_geometry,
    project_2d_part_hints_to_3d,
)
from evidencescene.affordance.articulation_query import _obb_camera_facing_face_and_normal
from evidencescene.affordance.grasp_6dof import _evaluate_6dof_finger_pads_world
from evidencescene.primitives.calibrated_frame import (
    CalibratedRGBDFrame,
    _assess_wrist_near_field_occupancy,
    assess_lift_site_evacuation,
    normalize_distortion_coeffs,
)
from evidencescene.primitives.geometry import _backproject_masked_depth
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    EntityGeometry3D,
    SpatialRelationEvaluator,
    WorkspaceRegion3D,
    evaluate_local_roi_change_views,
)
from evidencescene.spatial_relations.roi_projection import project_snapshot_entities
from evidencescene.spatial_relations.geometry import _obb_xy_mask_on_grid
from evidencescene.spatial_runtime import EvidenceSceneRuntime, RGBDFrameInput
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    MeasuredAffordanceAnchor,
    SceneCursor,
    SceneStore,
)
from evidencescene.surface.object_surface_fusion import RevisableSurfelMap
from evidencescene.surface.persistent_static_surface import (
    PersistentPlanarSurfaceConfig,
    PersistentPlanarSurfaceReconstructor,
)
from evidencescene.surface.measured_mesh import SurfaceMeshConfig
from evidencescene.volumetric.geometry_ops import _evaluate_obb_ray_visibility
from evidencescene.volumetric.graph_types import CalibratedViewAdapter, OrientedBox3D
from evidencescene.volumetric.precision_mating import (
    PrecisionFeature3D,
    assess_mating_alignment,
)
from evidencescene.volumetric.scene_delta import compute_scene_delta
from evidencescene.volumetric.standing_and_rgb import project_rgb_mask_to_plane
from evidencescene.volumetric.tracking_4d import DynamicTracker4D
from evidencescene.volumetric.visual_odometry import RgbdVisualOdometryAdapter


def _look_at_opencv(cam_pos: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= np.linalg.norm(z_axis)
    up_v = np.asarray(up, dtype=np.float64)
    if abs(float(np.dot(z_axis, up_v / np.linalg.norm(up_v)))) > 0.99:
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up_v)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _quat_wxyz_from_rot(R: np.ndarray) -> tuple[float, float, float, float]:
    qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()
    return (float(qw), float(qx), float(qy), float(qz))


def _make_flat_obs(
    *,
    camera_id: str = "cam0",
    obs_id: str = "o0",
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 0.80),
    depth_val: float = 0.80,
    rgb_val: tuple[int, int, int] = (120, 140, 160),
    width: int = 80,
    height: int = 60,
    has_rgb: bool = True,
    exclude_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    far_plane_is_free_space: bool = False,
    obs_ns: int = 1_000_000,
) -> CalibratedCameraObservation:
    T = _look_at_opencv(cam_pos, (cam_pos[0], cam_pos[1], 0.0), up=(0.0, 1.0, 0.0))
    K = np.array([[100.0, 0.0, width * 0.5], [0.0, 100.0, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dep = np.full((height, width), depth_val, dtype=np.float32)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    if has_rgb:
        rgb[..., 0] = rgb_val[0]
        rgb[..., 1] = rgb_val[1]
        rgb[..., 2] = rgb_val[2]
    return CalibratedCameraObservation(
        camera_id=camera_id,
        observation_id=obs_id,
        rgb=rgb,
        depth_m=dep,
        intrinsics_matrix=K,
        camera_position_m=cam_pos,
        camera_quaternion_wxyz=_quat_wxyz_from_rot(T[:3, :3]),
        sensor_clock_id="sim",
        observation_ns=obs_ns,
        camera_convention="opencv",
        exclude_mask=exclude_mask,
        valid_mask=valid_mask,
        far_plane_is_free_space=far_plane_is_free_space,
        has_rgb=has_rgb,
    )


# ---------------------------------------------------------------------------
# Wave 1: Native kernels, PersistentStaticSurface, ObjectSurfaceFusion
# ---------------------------------------------------------------------------


def test_wave1_backproject_float_depth_scale_and_surface_fusion_rgb_preservation() -> None:
    depth_f = np.full((8, 8), 1000.0, dtype=np.float32)  # 1000 mm in float32
    mask = np.ones((8, 8), dtype=bool)
    K = np.array([[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = _backproject_masked_depth(depth_f, mask, K, pixel_stride=1, depth_scale_m=0.001)
    assert len(pts) == 64
    assert np.allclose(pts[:, 2], 1.0, atol=1e-5)

    # RevisableSurfelMap: _totals & shadow_discard_retired_contributions must preserve RGB colors (not wipe to 0)
    fus = RevisableSurfelMap(voxel_size_m=0.01, maximum_voxels=256, maximum_live_bytes=1_000_000)
    pts_w = np.array([[0.10, 0.20, 0.05], [0.20, 0.20, 0.05]], dtype=np.float64)
    rgb_w = np.array([[210, 40, 20], [50, 220, 60]], dtype=np.uint8)
    fus.update({"obs_0": ("cam0", pts_w, rgb_w)})
    # Force `_totals` materialization + shadow discard on one retired voxel
    _ = fus._totals
    fus.shadow_discard_retired_contributions([tuple(fus._col_keys[0].tolist())])
    snap_out = fus.snapshot(minimum_observation_support=1, maximum_point_count=16, include_colors=True)
    pts_out, rgb_out = snap_out[0], snap_out[-1]
    assert len(pts_out) >= 1
    assert rgb_out is not None and float(np.max(rgb_out)) > 150.0


def test_wave1_persistent_static_surface_rollback_on_first_budget_error() -> None:
    cfg = PersistentPlanarSurfaceConfig(mesh=SurfaceMeshConfig(cell_size_m=0.05, maximum_grid_cells=2))
    surf = PersistentPlanarSurfaceReconstructor(config=cfg)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    cols = np.full((4, 3), 120, dtype=np.uint8)
    res = surf.integrate_points(
        pts,
        cols,
        plane_normal=(0.0, 0.0, 1.0),
        plane_offset_m=0.0,
        plane_support_count=200,
        plane_rmse_m=0.001,
        coordinate_frame="world",
        timestamp_ns=100,
        observation_id="o_fail",
    )
    assert res.accepted is False and res.status == "grid_budget_exceeded"
    # After first-observation budget failure, coordinate frame must remain uninitialized (rolled back!)
    assert surf._coordinate_frame is None
    assert surf._plane_normal is None


# ---------------------------------------------------------------------------
# Wave 2: SceneStore immutability, bounded view cache, ingest atomic validation
# ---------------------------------------------------------------------------


def test_wave2_deep_freeze_metadata_and_view_cache_bound() -> None:
    cur = SceneCursor("s_immut", 0, 1)
    raw_meta = {"proposed_world_xyz_m": [0.5, 0.5, 0.08], "nested": {"k": [1, 2]}}
    lc = EntityLifecycleRecord(
        entity_id="cup",
        state="unknown",
        world_xyz_m=(0.0, 0.0, 0.05),
        last_verified_cursor=cur,
        metrics=raw_meta,
    )
    # Mutating original caller dict/lists must NOT affect frozen record
    raw_meta["nested"]["k"].append(99)
    raw_meta["proposed_world_xyz_m"][0] = 999.0
    assert lc.metrics["proposed_world_xyz_m"] == [0.5, 0.5, 0.08]
    assert lc.metrics["nested"]["k"] == [1, 2]
    with pytest.raises(TypeError):
        lc.metrics["nested"]["k"] = []  # type: ignore[index]
    with pytest.raises(TypeError):
        lc.metrics["proposed_world_xyz_m"][0] = 1.0  # type: ignore[index]

    anc = MeasuredAffordanceAnchor(
        anchor_id="a1",
        entity_id="cup",
        kind="grasp",
        world_xyz_m=(0.1, 0.2, 0.3),
        cursor=cur,
        metadata={"tags": ["rim"]},
    )
    with pytest.raises(TypeError):
        anc.metadata["tags"] = []  # type: ignore[index]

    # SceneStore view record retention must remain bounded even with pinned keys at the front
    store = SceneStore("world", scene_id="s_views", max_retained_snapshots=16)
    c0 = store.snapshot().cursor
    store.store_view_record(c0, {"views": {}}, max_retained=3, is_baseline=True)
    for i in range(1, 10):
        store.store_view_record(SceneCursor("s_views", 0, i), {"views": {}}, max_retained=3)
    assert store.retained_view_record_count <= 4  # baseline + at most 3 recent


def test_wave2_calibration_id_and_depth_only_has_rgb_and_non_finite_ingest_guard() -> None:
    obs_a = _make_flat_obs(width=80, height=60)
    obs_b = _make_flat_obs(width=64, height=48)
    assert obs_a.calibration_id != obs_b.calibration_id

    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at_opencv((0.0, 0.0, 0.8), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    cf_depth_only = CalibratedRGBDFrame(
        camera_id="d_only",
        depth_m=np.full((60, 80), 0.8, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        rgb_u8=None,
    )
    cco = CalibratedCameraObservation.from_calibrated_frame(cf_depth_only)
    assert cco.has_rgb is False

    # Reject non-finite pose in ingest_frames BEFORE advancing revision
    rt = EvidenceSceneRuntime(frame_id="world")
    rev_before = rt.snapshot().cursor.revision
    T_nan = T.copy()
    T_nan[0, 3] = float("nan")
    with pytest.raises(ValueError):
        rt.ingest_frames(
            [
                RGBDFrameInput(
                    camera_id="cam0",
                    rgb_u8=np.full((60, 80, 3), 128, dtype=np.uint8),
                    depth_m=np.full((60, 80), 0.8, dtype=np.float32),
                    intrinsics_3x3=K,
                    world_from_camera_4x4=T_nan,
                )
            ],
            clock_id="sim",
            observation_ns=100,
        )
    assert rt.snapshot().cursor.revision == rev_before


# ---------------------------------------------------------------------------
# Wave 3: Camera, ROI projection, lift evacuation, receptacles, tilted OBBs
# ---------------------------------------------------------------------------


def test_wave3_distortion_padding_edge_patch_and_pose_invariant_lift_evacuation() -> None:
    # 2-coeff distortion tuple must zero-pad cleanly to 4 elements and rectify without OpenCV error
    padded = normalize_distortion_coeffs((0.05, -0.02))
    assert len(padded) == 4 and padded == (0.05, -0.02, 0.0, 0.0)
    K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T0 = _look_at_opencv((0.0, 0.0, 0.80), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    fr = CalibratedRGBDFrame(
        camera_id="cam0",
        depth_m=np.full((48, 64), 0.80, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T0,
        distortion_coeffs=(0.05, -0.02),
    )
    rect = fr.rectified()
    assert rect.already_rectified
    # Right/bottom sub-pixel edge [w - 0.5, w) on an unmasked frame must clamp cleanly instead of failing out_of_bounds
    fr_clean = CalibratedRGBDFrame(
        camera_id="cam0",
        depth_m=np.full((48, 64), 0.80, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T0,
    )
    sp = fr_clean.sample_depth_patch(63.8, 47.8, patch_radius_px=1)
    assert sp["valid"] is True

    # Wrist near-field occupancy must fail closed when valid pixel fraction < 35%
    sparse_d = np.full((100, 100), np.nan, dtype=np.float32)
    sparse_d[20:26, 20:26] = 0.50  # 36 valid pixels >= 20, but << 35% of ROI!
    w_fr = CalibratedRGBDFrame("wrist", depth_m=sparse_d, intrinsics_3x3=K, world_from_camera_4x4=T0, mount="wrist")
    w_res = _assess_wrist_near_field_occupancy(w_fr)
    assert w_res["state"] == "occluded_unknown"

    # Pose-invariant lift site evacuation: camera pulls back +10 cm while object stays at z=0.06 -> MUST stay "occupied"!
    f_pre = CalibratedRGBDFrame("head", depth_m=np.full((48, 64), 0.74, dtype=np.float32), intrinsics_3x3=K, world_from_camera_4x4=T0, mount="head")
    T_back = _look_at_opencv((0.0, 0.0, 0.90), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    f_post_moved = CalibratedRGBDFrame("head", depth_m=np.full((48, 64), 0.84, dtype=np.float32), intrinsics_3x3=K, world_from_camera_4x4=T_back, mount="head")
    evac = assess_lift_site_evacuation((0.0, 0.0, 0.06), {"head": f_pre}, {"head": f_post_moved})
    assert evac["state"] == "occupied", evac


def test_wave3_roi_projection_masked_center_depth_only_and_4cam_tie_and_tilted_obb() -> None:
    excl = np.zeros((60, 80), dtype=bool)
    excl[28:33, 38:43] = True  # Center masked while outer ring of radius-3 patch is valid
    obs_masked = _make_flat_obs(exclude_mask=excl)
    store_p = SceneStore("proj_masked")
    proj = project_snapshot_entities(
        store_p.snapshot(),
        obs_masked,
        query_points_xyz_m={"p0": (0.0, 0.0, 0.0)},
        patch_radius_px=3,
    )
    assert proj.query_points[0].occlusion_status == "masked"

    # 4-camera 50/50 split (2 visible-changed +1.5 cm inside ROI sphere vs 2 unchanged) MUST return decision="unknown"
    b_views = {f"c{i}": _make_flat_obs(camera_id=f"c{i}", obs_id=f"b{i}", depth_val=0.80) for i in range(4)}
    a_views = {
        "c0": _make_flat_obs(camera_id="c0", obs_id="a0", depth_val=0.785),
        "c1": _make_flat_obs(camera_id="c1", obs_id="a1", depth_val=0.785),
        "c2": _make_flat_obs(camera_id="c2", obs_id="a2", depth_val=0.80),
        "c3": _make_flat_obs(camera_id="c3", obs_id="a3", depth_val=0.80),
    }
    cur_b = SceneCursor("roi_tie", 0, 1)
    cur_a = SceneCursor("roi_tie", 0, 2)
    ver = evaluate_local_roi_change_views(
        b_views,
        a_views,
        (0.0, 0.0, 0.0),
        0.04,
        before_cursor=cur_b,
        after_cursor=cur_a,
        supporting_observations=(),
        decision_ns=None,
        decision_clock_id=None,
        freshness_status="fresh",
        fresh_metrics={},
        recommended_mobile_camera_id="c0",
    )
    assert ver.decision == "unknown" and ver.reason == "local_roi_multi_view_conflict"
    assert ver.reobservation_hint is not None

    # Depth-only views (has_rgb=False) must NOT trigger false appearance changes
    b_d = {"c0": _make_flat_obs(camera_id="c0", obs_id="bd0", depth_val=0.80, has_rgb=False)}
    a_d = {"c0": _make_flat_obs(camera_id="c0", obs_id="ad0", depth_val=0.80, rgb_val=(255, 0, 0), has_rgb=True)}
    ver_d = evaluate_local_roi_change_views(
        b_d,
        a_d,
        (0.0, 0.0, 0.0),
        0.04,
        before_cursor=cur_b,
        after_cursor=cur_a,
        supporting_observations=(),
        decision_ns=None,
        decision_clock_id=None,
        freshness_status="fresh",
        fresh_metrics={},
        recommended_mobile_camera_id="c0",
    )
    assert ver_d.decision == "unchanged" and ver_d.appearance_delta is None

    # Pitched 90-deg OBB (tall 20 cm rod lying horizontally along +X via pitch): XY mask must cover [-0.10, +0.10] in X!
    R_pitch = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
    obb_spec = (np.array([0.0, 0.0, 0.05]), np.array([0.04, 0.04, 0.20]), R_pitch)
    pts_x = np.array([0.0, 0.08, -0.08, 0.14])
    pts_y = np.array([0.0, 0.0, 0.0, 0.0])
    m_xy = _obb_xy_mask_on_grid(obb_spec, pts_x, pts_y)
    assert m_xy.tolist() == [True, True, True, False]


def test_wave3_receptacle_get_read_only_and_far_plane_memory_carving() -> None:
    ev = SpatialRelationEvaluator("rec_ro")
    v0 = _make_flat_obs(depth_val=0.80)
    ev.register_baseline({"cam0": v0})
    reg = WorkspaceRegion3D(
        region_id="bin1",
        mode="concave_container",
        support_plane_z_m=0.0,
        floor_z_m=0.0,
        rim_z_m=0.08,
        outer_bounds_xy_m=(-0.10, 0.10, -0.10, 0.10),
        interior_bounds_xy_m=(-0.08, 0.08, -0.08, 0.08),
        center_xy_m=(0.0, 0.0),
        source_observation=ev._resolve_record(None).supporting["cam0"],
    )
    ev.store.commit_bundle(ev.store.snapshot().cursor, regions={"bin1": reg}, cause="observation")
    assert "bin1" not in ev._receptacles
    got = ev.get_receptacle("bin1")
    assert got is not None and "bin1" not in ev._receptacles  # read-only!

    # Far-plane free pixel carves stale merged region memory
    cur_before_mem = ev.store.snapshot().cursor
    ev.record_region_interior_memory("bin1", got, {"cam0": v0}, cursor=cur_before_mem)
    cur = ev.store.snapshot().cursor
    assert cur.revision == cur_before_mem.revision + 1
    assert ev.find_merged_region_memory_for_point((0.0, 0.0, 0.04), target_cursor=cur_before_mem) is None
    assert ev.find_merged_region_memory_for_point((0.0, 0.0, 0.04), target_cursor=cur) is not None
    dep_fp = np.full((60, 80), np.nan, dtype=np.float32)
    dep_fp[:10, :10] = 0.80  # >= 16 finite foreground pixels for verified open-backdrop sensor
    T = _look_at_opencv((0.0, 0.0, 0.80), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    v_fp = CalibratedCameraObservation(
        camera_id="cam0",
        observation_id="fp1",
        rgb=np.zeros((60, 80, 3), dtype=np.uint8),
        depth_m=dep_fp,
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.0, 0.80),
        camera_quaternion_wxyz=_quat_wxyz_from_rot(T[:3, :3]),
        sensor_clock_id="sim",
        observation_ns=2_000_000,
        camera_convention="opencv",
        far_plane_is_free_space=True,
    )
    assert ev.find_merged_region_memory_for_point((0.0, 0.0, 0.04), target_cursor=cur, live_views={"cam0": v_fp}) is None


# ---------------------------------------------------------------------------
# Wave 4: Camera-centered VO, 4D tracking, OBB frustum coverage, scene_delta, mating
# ---------------------------------------------------------------------------


def test_wave4_vo_far_from_origin_camera_centered_and_scene_delta_absent_both() -> None:
    # Build a textured 3D corner scene shifted +30 m away from world origin to verify camera-centered VO!
    offset = np.array([30.0, -25.0, 2.0], dtype=np.float64)
    K = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_true = _look_at_opencv(offset + np.array([0.0, -1.2, 0.8]), offset + np.array([0.0, 0.0, 0.15]))

    def _render_corner(T_cam: np.ndarray) -> CalibratedViewAdapter:
        h, w = 120, 160
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        d_c = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1)
        R = T_cam[:3, :3]
        o = T_cam[:3, 3]
        d_w = d_c @ R.T
        t_best = np.full((h, w), np.inf, dtype=np.float64)
        # 3 orthogonal planes around `offset`: floor z=offset[2], back wall y=offset[1]+0.4, side wall x=offset[0]+0.4
        for ax_i, plane_v in ((2, offset[2]), (1, offset[1] + 0.4), (0, offset[0] + 0.4)):
            denom = d_w[..., ax_i]
            ok = np.abs(denom) > 1e-6
            t = np.where(ok, (plane_v - o[ax_i]) / np.where(ok, denom, 1.0), np.inf)
            t = np.where(t > 0.05, t, np.inf)
            t_best = np.minimum(t_best, t)
        depth_m = np.where(np.isfinite(t_best), t_best, np.nan).astype(np.float32)
        pts_w = o[None, None, :] + t_best[..., None] * d_w
        # Deterministic high-contrast checkerboard texture anchored in world coordinates for SIFT
        tx = np.floor((pts_w[..., 0] - offset[0]) * 18.0).astype(np.int32)
        ty = np.floor((pts_w[..., 1] - offset[1]) * 18.0).astype(np.int32)
        tz = np.floor((pts_w[..., 2] - offset[2]) * 18.0).astype(np.int32)
        pat = ((tx ^ ty ^ tz) & 1).astype(np.uint8)
        rgb = np.stack([60 + pat * 160, 80 + ((tx + tz) & 1).astype(np.uint8) * 140, 100 + ((ty + tz) & 1).astype(np.uint8) * 120], axis=-1).astype(np.uint8)
        return CalibratedViewAdapter(
            camera_id="vo_cam",
            rgb_u8=rgb,
            depth_m=depth_m,
            intrinsics_3x3=K,
            world_from_camera_4x4=T_cam,
        )

    vo = RgbdVisualOdometryAdapter()
    v_ref = _render_corner(T_true)
    vo.align_frame(v_ref, pose_source="calibrated_known", update_reference_on_success=True)

    # Perturb prior pose by 3 cm translation + 2 deg yaw at 30 m from origin!
    T_noisy = T_true.copy()
    T_noisy[:3, :3] = Rotation.from_euler("z", 2.0, degrees=True).as_matrix() @ T_noisy[:3, :3]
    T_noisy[:3, 3] = T_noisy[:3, 3] + np.array([0.025, -0.020, 0.015])
    v_q = CalibratedViewAdapter(
        camera_id="vo_cam",
        rgb_u8=v_ref.rgb_u8,
        depth_m=v_ref.depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_noisy,
    )
    res = vo.align_frame(v_q, pose_source="noisy_odometry", update_reference_on_success=True)
    assert res.method == "rgbd_icp_sift", res
    T_est = res.pose_matrix()
    assert T_est is not None
    assert float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])) < 0.015

    # scene_delta: entity absent from both before & after returns clean "unknown" instead of AssertionError
    d_rep = compute_scene_delta(
        {}, {}, before_cursor=SceneCursor("s", 0, 1), after_cursor=SceneCursor("s", 0, 2), entity_ids=["ghost_id"]
    )
    assert d_rep.entity_deltas["ghost_id"].delta_class == "unknown"
    assert "ghost_id" in d_rep.unobserved_entity_ids


def test_wave4_obb_frustum_majority_standing_nan_and_mating_tip_and_slot_closed() -> None:
    # 1. OBB mostly outside frustum (only 1 edge corner visible & empty) must NOT return "observed_free"
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at_opencv((0.0, 0.0, 0.80), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
    view = CalibratedViewAdapter(
        camera_id="c0",
        rgb_u8=np.full((60, 80, 3), 120, dtype=np.uint8),
        depth_m=np.full((60, 80), 0.80, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
    )
    # FOV half-width at z=0 is 0.4 * 0.80 = 0.32 m; place 20 cm OBB center at x=0.36 (outside FOV, left face at 0.29 inside!)
    obb_edge = OrientedBox3D(
        center_xyz_m=(0.36, 0.0, 0.05),
        extents_xyz_m=(0.20, 0.06, 0.06),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(1.0, 0.0, 0.0),
        up_alignment_cos=1.0,
    )
    ray_st, _ = _evaluate_obb_ray_visibility(obb_edge, [view])
    assert ray_st != "observed_free", ray_st

    # 2. standing_and_rgb rejects NaN pixel_uv / bbox_xyxy cleanly
    bad_px = project_rgb_mask_to_plane(K, T, plane_z_m=0.0, pixel_uv=(float("nan"), 10.0))
    assert bad_px["valid"] is False
    bad_bb = project_rgb_mask_to_plane(K, T, plane_z_m=0.0, bbox_xyxy=(0.0, 0.0, float("inf"), 10.0))
    assert bad_bb["valid"] is False

    # 3. Mating alignment: cursorless female slot_groove with masked interior must fail closed to "unknown"
    excl_all = np.ones((60, 80), dtype=bool)
    v_masked = CalibratedViewAdapter(
        camera_id="c0",
        rgb_u8=np.full((60, 80, 3), 120, dtype=np.uint8),
        depth_m=np.full((60, 80), 0.80, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        exclude_mask=excl_all,
    )
    female_slot = PrecisionFeature3D(
        kind="slot_groove",
        center_xyz_m=(0.0, 0.0, 0.04),
        axis_unit_xyz=(0.0, 0.0, 1.0),
        primary_size_m=0.015,
        secondary_size_m=0.060,
        secondary_axis_xyz=(1.0, 0.0, 0.0),
        fit_rmse_m=0.001,
        inlier_count=40,
        observability="verified",
        cursor=None,
    )
    male_peg = {"tip_xyz_m": (0.0, 0.0, 0.03), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.010}
    mv = assess_mating_alignment([v_masked], male_peg, female_slot, cursor=SceneCursor("m", 0, 2))
    assert mv.decision == "unknown"

    # 4. >50% inserted male PrecisionFeature3D peg must NOT flip tip to trailing end!
    cur_m = SceneCursor("m2", 0, 1)
    female_bore = PrecisionFeature3D(
        kind="bore_hole",
        center_xyz_m=(0.0, 0.0, 0.05),
        axis_unit_xyz=(0.0, 0.0, 1.0),
        primary_size_m=0.020,
        secondary_size_m=0.040,
        secondary_axis_xyz=None,
        fit_rmse_m=0.001,
        inlier_count=50,
        observability="verified",
        cursor=cur_m,
        metrics={"cavity_verified": True},
    )
    # 6 cm peg whose center is at z=0.04 (leading tip at z=0.01 = 4 cm inserted, >50% of 6 cm length!)
    male_deep = PrecisionFeature3D(
        kind="thin_rod",
        center_xyz_m=(0.0, 0.0, 0.04),
        axis_unit_xyz=(0.0, 0.0, 1.0),
        primary_size_m=0.012,
        secondary_size_m=0.060,
        secondary_axis_xyz=None,
        fit_rmse_m=0.001,
        inlier_count=50,
        observability="verified",
        cursor=cur_m,
    )
    # Visible seam at z=0.05 (camera at z=0.80 -> depth 0.75)
    v_open = CalibratedViewAdapter(
        camera_id="c0",
        rgb_u8=np.full((60, 80, 3), 120, dtype=np.uint8),
        depth_m=np.full((60, 80), 0.75, dtype=np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
    )
    mv_deep = assess_mating_alignment([v_open], male_deep, female_bore, cursor=cur_m)
    assert mv_deep.insertion_depth_m is not None and mv_deep.insertion_depth_m == pytest.approx(0.04, abs=1e-4)

    # 5. Tracking 4D: sync_from_entity_states preserves release_anchor_xyz_m during settling
    tr = DynamicTracker4D()
    from evidencescene.volumetric.graph_types import HeightDistribution3D, ObjectState3D

    st_a = ObjectState3D(
        entity_id="blk",
        obb=OrientedBox3D(
            center_xyz_m=(0.0, 0.0, 0.03),
            extents_xyz_m=(0.05, 0.05, 0.06),
            rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            principal_axis_xyz=(1.0, 0.0, 0.0),
            up_alignment_cos=1.0,
        ),
        height=HeightDistribution3D(0.0, 0.005, 0.03, 0.055, 0.06, 0.0, 0.0),
        surface_ref=None,
        voxel_count=100,
        mean_lab=(128.0, 128.0, 128.0),
        lab_hist=tuple([0.0] * 24),
        supported_by=(),
        contained_in=(),
        visibility="verified",
        observing_camera_ids=("c0",),
        last_verified_cursor=cur_m,
        provenance_sources=("rgbd_cluster",),
    )
    tr.sync_from_entity_states({"blk": st_a})
    tr.notify_released("blk", anchor_xyz_m=(0.20, 0.0, 0.03))
    tr.sync_from_entity_states({"blk": st_a})
    assert tr._memory["blk"].last_centroid_xyz_m == (0.20, 0.0, 0.03)


# ---------------------------------------------------------------------------
# Wave 5: Affordance parts, 6-DoF pads, prior consistency, read-only articulation
# ---------------------------------------------------------------------------


def test_wave5_parts_pads_proposal_validation_and_prior_consistency() -> None:
    # 1. project_2d_part_hints_to_3d rejects NaN / inverted / off-screen bboxes cleanly
    obs = _make_flat_obs()
    pts3 = project_2d_part_hints_to_3d(
        {"cam0": obs},
        {
            "nan_box": {"bbox": (float("nan"), 0.0, 10.0, 10.0)},
            "inv_box": {"bbox": (20.0, 20.0, 10.0, 10.0)},
            "off_box": {"bbox": (200.0, 200.0, 220.0, 220.0)},
            "ok_pt": {"point_uv": (40, 30)},
        },
        default_camera_id="cam0",
    )
    assert "nan_box" not in pts3 and "inv_box" not in pts3 and "off_box" not in pts3
    assert "ok_pt" in pts3

    # 2. detect_hollow_rim_geometry with unobserved interior (`obs=False` in center) must NOT fabricate hollow=True
    nx, ny = 60, 60
    pitch = 0.003
    zmax = np.full((nx, ny), -np.inf, dtype=np.float64)
    obs_g = np.zeros((nx, ny), dtype=bool)
    ent_m = np.zeros((nx, ny), dtype=bool)
    ii, jj = np.mgrid[0:nx, 0:ny]
    r_m = np.hypot((ii - 30) * pitch, (jj - 30) * pitch)
    rim_ring = (r_m >= 0.045) & (r_m <= 0.055)
    zmax[rim_ring] = 0.08
    obs_g[rim_ring] = True
    ent_m[rim_ring] = True
    hol_unobs = detect_hollow_rim_geometry(zmax, ent_m, gx0=-0.09, gy0=-0.09, pitch_m=pitch, support_plane_z_m=0.0, obs=obs_g)
    assert hol_unobs is not None and hol_unobs.is_hollow is False

    # 3. _evaluate_6dof_finger_pads_world enforces open_jaw_span_m >= closed_jaw_span_m + 0.004
    ok_p, _, _, _, _, rsn = _evaluate_6dof_finger_pads_world(
        (0.0, 0.0, 0.05),
        (0.0, 0.0, -1.0),
        (1.0, 0.0, 0.0),
        open_jaw_span_m=0.040,
        closed_jaw_span_m=0.060,
        finger_thickness_m=0.012,
        finger_pad_length_m=0.040,
        support_plane_z_m=0.0,
        entity_mask=ent_m,
        zmax=zmax,
        gx0=-0.09,
        gy0=-0.09,
        pitch_m=pitch,
        obs_xy=np.zeros((0, 2), dtype=np.float64),
    )
    assert ok_p is False and rsn == "object_exceeds_open_jaw_span"

    # 4. AffordanceProposal rejects NaN jaw_yaw_rad
    with pytest.raises(ValueError):
        AffordanceProposal(
            affordance_type="grasp_body",
            target_part="body",
            approach_mode="top_down",
            grasp_xyz_m=(0.0, 0.0, 0.05),
            safe_top_reference_xyz_m=(0.0, 0.0, 0.08),
            pregrasp_xyz_m=(0.0, 0.0, 0.16),
            jaw_yaw_rad=float("nan"),
            required_jaw_width_m=0.05,
            clearance_m=0.05,
            table_clearance_m=0.05,
            score=0.5,
            reason="test",
        )

    # 5. check_prior_consistency must NOT let a wide 20 cm slab pass as a "tipped" 5 cm bottle
    spec_bottle = ObjectAffordanceSpec.from_dict(
        {
            "spec_id": "narrow_bottle",
            "archetype": "bottle",
            "height_range_m": [0.16, 0.24],
            "minor_width_range_m": [0.04, 0.07],
            "major_length_range_m": [0.04, 0.07],
            "provenance": None,
        }
    )
    wide_slab = EntityGeometry3D(
        entity_id="slab",
        support_plane_z_m=0.0,
        base_z_m=0.0,
        top_z_m=0.055,
        height_m=0.055,
        bounds_xyz_m=(-0.10, 0.10, -0.10, 0.10, 0.0, 0.055),
        extents_xyz_m=(0.20, 0.20, 0.055),
        centroid_xyz_m=(0.0, 0.0, 0.027),
        top_centroid_xyz_m=(0.0, 0.0, 0.055),
        minor_width_m=0.20,
        major_length_m=0.20,
        principal_axis_yaw_rad=0.0,
        point_count=100,
        area_cm2=400.0,
        raw_seed_xyz_m=(0.0, 0.0, 0.055),
    )
    pv = check_prior_consistency(wide_slab, spec_bottle)
    assert pv.status == "conflict"


def test_wave5_articulation_read_only_and_explicit_axis_sign() -> None:
    # 1. Explicit signed axis_hint must NOT be flipped by camera position
    obb = OrientedBox3D(
        center_xyz_m=(0.0, 0.0, 0.10),
        extents_xyz_m=(0.10, 0.10, 0.10),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(1.0, 0.0, 0.0),
        up_alignment_cos=1.0,
    )
    _, pull = _obb_camera_facing_face_and_normal(obb, np.array([0.0, -1.0, 0.2]), axis_hint=np.array([0.0, 1.0, 0.0]))
    assert pull[1] > 0.99  # preserved caller's +Y sign despite camera at -Y

    # 2. Read-only query_articulation(publish_anchors=False) must NEVER advance revision or mutate baselines!
    ev = SpatialRelationEvaluator("artic_ro")
    obs0 = _make_flat_obs(depth_val=0.80)
    ev.register_baseline({"cam0": obs0})
    an = AffordanceAnalyzer(ev)
    assert an.register_revolute_fixture("door0", camera_id="cam0", panel_pixel_uv=(40, 30), hinge_xyz_m=(-0.15, 0.0, 0.0))
    # Simulate an unaligned epoch reset leaving the baseline in epoch_reset_vo_abstained from a prior epoch
    old_e = an._revolute_baselines["door0"]
    ab_e = (*old_e[:3], old_e[3] - 1, *old_e[4:7], {**dict(old_e[7]), "status": "epoch_reset_vo_abstained"})
    ev.store.commit_bundle(ev.store.snapshot().cursor, revolute_baselines={"door0": ab_e}, cause="observation")
    cur_before = ev.store.snapshot().cursor
    base_before = an._revolute_baselines["door0"]
    # Passing hinge_xyz_m hint alone with publish_anchors=False must NOT silently reanchor or advance revision!
    res_ro = an.query_articulation("door0", hinge_xyz_m=(-0.15, 0.0, 0.0), publish_anchors=False)
    assert ev.store.snapshot().cursor == cur_before
    assert an._revolute_baselines["door0"] is base_before
    assert res_ro["status"] == "unknown" and res_ro["state"] == "unknown" and "cursor" in res_ro

    # Even with explicit reanchor_hinge_xyz_m + reanchor_panel_xyz_m, publish_anchors=False MUST NOT mutate baselines or revision!
    res_ephem = an.query_articulation(
        "door0",
        reanchor_hinge_xyz_m=(-0.15, 0.0, 0.0),
        reanchor_panel_xyz_m=(0.0, 0.0, 0.0),
        publish_anchors=False,
    )
    assert ev.store.snapshot().cursor == cur_before
    assert an._revolute_baselines["door0"] is base_before
    assert "cursor" in res_ephem

    # Stateless unknown fixture also returns unified ("status", "state", "cursor") schema (no "status": "ok")
    res_miss = an.query_articulation("no_such_fixture")
    assert res_miss["status"] == "unavailable" and res_miss["state"] == "unavailable"
    assert "cursor" in res_miss and "scene_cursor" not in res_miss and "decision" not in res_miss


def test_hollow_rim_interior_floor_source_is_disclosed() -> None:
    """A missing centre, a support-plane hypothesis and free space under the mouth must never
    serialize like a measured floor depth (es-vhb)."""
    from evidencescene.spatial_relations.camera import CalibratedCameraObservation

    nx = ny = 60
    pitch = 0.003
    gx0 = gy0 = -0.09
    ii, jj = np.mgrid[0:nx, 0:ny]
    r_m = np.hypot((ii - 30) * pitch, (jj - 30) * pitch)
    rim_ring = (r_m >= 0.045) & (r_m <= 0.055)
    core = r_m <= 0.030

    def detect(center_z=None, *, with_obs=True, views=None):
        zmax = np.full((nx, ny), -np.inf, dtype=np.float64)
        obs = np.zeros((nx, ny), dtype=bool)
        mask = np.zeros((nx, ny), dtype=bool)
        zmax[rim_ring] = 0.08
        obs[rim_ring] = True
        mask[rim_ring] = True
        if center_z is not None:
            zmax[core] = center_z
            obs[core] = True
            mask[core] = True
        return detect_hollow_rim_geometry(
            zmax, mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=0.0,
            obs=obs if with_obs else None, views=views,
        )

    empty, flat, recess = detect(), detect(0.08), detect(0.035)
    # A ring with no observed centre cells is not the same receipt as a measured flat centre.
    assert empty.center_floor_source == "unobserved"
    assert empty.center_floor_z_m is None and empty.depression_m is None and empty.is_hollow is False
    assert flat.center_floor_source == "measured_entity_interior"
    assert flat.center_floor_z_m == pytest.approx(0.08) and flat.depression_m == pytest.approx(0.0)
    assert flat.is_hollow is False and empty != flat
    # Positive direct-recess control keeps its measured depth.
    assert recess.center_floor_source == "measured_entity_interior"
    assert recess.depression_m == pytest.approx(0.045) and recess.is_hollow is True

    # Without an observation mask the support plane stays a hypothesis, never a measured floor.
    legacy = detect(with_obs=False)
    assert legacy.center_floor_source == "support_plane_hypothesis"
    assert legacy.center_floor_z_m is None and legacy.depression_m is None and legacy.is_hollow is False
    assert legacy.assumed_floor_z_m == pytest.approx(0.0)

    def downward_view(endpoint_z: float) -> CalibratedCameraObservation:
        return CalibratedCameraObservation(
            camera_id="overhead", observation_id=f"o-{endpoint_z}", sensor_clock_id="rig", observation_ns=1,
            rgb=np.zeros((100, 100, 3), dtype=np.uint8),
            depth_m=np.full((100, 100), 0.40 - endpoint_z, dtype=np.float64),
            intrinsics_matrix=np.array([[200.0, 0.0, 50.0], [0.0, 200.0, 50.0], [0.0, 0.0, 1.0]]),
            camera_position_m=(0.0015, 0.0015, 0.40), camera_quaternion_wxyz=(0.0, 1.0, 0.0, 0.0),
            camera_convention="opencv",
        )

    # Free rays below the mouth bound the recess; they do not measure the floor, and two views
    # ending at different depths must not report the same depth.
    deep, shallow = detect(views=(downward_view(0.030),)), detect(views=(downward_view(0.045),))
    assert deep.center_floor_source == shallow.center_floor_source == "free_space_bound"
    assert deep.center_floor_z_m is None and deep.depression_m is None
    assert deep.recess_depth_lower_bound_m == pytest.approx(0.050, abs=1e-3)
    assert shallow.recess_depth_lower_bound_m == pytest.approx(0.035, abs=1e-3)
    assert deep.is_hollow is True and shallow.is_hollow is True
