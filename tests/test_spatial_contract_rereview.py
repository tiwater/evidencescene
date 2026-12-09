"""Independent public-SDK SceneClient synthetic acceptance tests for spatial contracts rereview.

Covers positive and negative acceptance criteria using ONLY public ``evidencescene`` SDK contracts:
  1. MVCC revision isolation for receptacles, fixtures, bound entities, watcher, CAS expected_cursor,
     and evicted historical cursors (Section 10.1).
  2. FK-vs-camera clock/timestamp sync and multi-arm / sibling-payload clearance ownership
     separating depth self-masking from analytic collision obstacles (Sections 10.3 & 10.4).
  3. Pure-geometry Top-K contact proposals with opaque entity_id invariance, explicit-only priors,
     non-censoring advisory coarse reach, and preserved jaw-width & neighbor rejections (Sections 10.5 & 10.6).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pytest

from evidencescene import (
    EffectorSpec,
    EffectorState,
    GripperSpec,
    HoldEntity,
    IngestConfig,
    PlaneHint,
    PrismaticFixtureSpec,
    ReachCapabilitySpec,
    ReceptacleSpec,
    RevisionConflict,
    RobotSpec,
    RobotState,
    SceneClient,
    SurfaceContinuityCheck,
    SweptPathQuery,
    WholeArmTrajectoryQuery,
)
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D, OrientedBox3D


def _look_at_T_wc(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build an OpenCV-convention world_from_camera 4x4 transform looking from cam_pos at target."""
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


def _render_box_scene_frame(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    table_z: float = 0.0,
    width: int = 160,
    height: int = 120,
    fx: float = 200.0,
    fy: float = 200.0,
    observation_ns: int = 10_000_000_000,
    clock_id: str = "rig_clock",
    observation_id: str | None = None,
    salt: int = 0,
) -> tuple[CalibratedRGBDFrame, np.ndarray]:
    """Ray-cast a calibrated synthetic tabletop + axis-aligned boxes into a CalibratedRGBDFrame.

    Returns ``(frame, world_points_hw3)``.
    """
    cx, cy = 0.5 * width, 0.5 * height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_T_wc(cam_pos, target)
    R_wc = T_wc[:3, :3]
    origin = T_wc[:3, 3]

    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    dirs_w = np.einsum("ij,hwj->hwi", R_wc, dirs_cam)

    # Intersect z = table_z plane first
    dz = dirs_w[..., 2]
    t_best = np.where(dz < -1e-6, (table_z - origin[2]) / np.where(dz < -1e-6, dz, -1.0), np.inf)
    rgb = np.full((height, width, 3), (182 + (salt % 5), 178, 172), dtype=np.uint8)

    # Exact slab ray-box intersection for each box ((x0, x1, y0, y1, z0, z1), color)
    for (x0, x1, y0, y1, z0, z1), color in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - origin) * inv_d
        t2 = (bmax - origin) * inv_d
        tmin = np.minimum(t1, t2)
        tmax = np.maximum(t1, t2)
        t_enter = np.max(tmin, axis=-1)
        t_exit = np.min(tmax, axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 1e-4)) & (t_enter < t_best) & (t_enter > 1e-4)
        t_best = np.where(hit, t_enter, t_best)
        rgb[hit] = np.asarray(color, dtype=np.uint8)

    # Because dirs_cam[..., 2] == 1.0, ray parameter t equals OpenCV z_cam directly!
    depth_m = np.where(np.isfinite(t_best), t_best, np.nan).astype(np.float32)
    world_pts = origin[None, None, :] + dirs_w * np.where(np.isfinite(t_best), t_best, 0.0)[..., None]

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        observation_ns=int(observation_ns),
        sensor_clock_id=str(clock_id),
        observation_id=observation_id or f"{camera_id}_obs_{observation_ns}_{salt}",
        min_depth_m=0.05,
        max_depth_m=3.0,
    )
    return frame, world_pts


def _project_world_to_uv(frame: CalibratedRGBDFrame, xyz: Sequence[float]) -> tuple[int, int]:
    T_cw = np.linalg.inv(frame.world_from_camera_4x4)
    p_c = T_cw[:3, :3] @ np.asarray(xyz, dtype=np.float64) + T_cw[:3, 3]
    assert p_c[2] > 1e-6
    u = float(frame.intrinsics_3x3[0, 0] * p_c[0] / p_c[2] + frame.intrinsics_3x3[0, 2])
    v = float(frame.intrinsics_3x3[1, 1] * p_c[1] / p_c[2] + frame.intrinsics_3x3[1, 2])
    return int(round(u)), int(round(v))


# =============================================================================
# 1. MVCC Revision Isolation (Item 1 / Section 10.1)
# =============================================================================


def test_mvcc_receptacle_upsert_revision_isolation_cas_watcher_and_eviction() -> None:
    """Reproduce and verify MVCC isolation for receptacles: pre-registration invisible, pre-move pinned,
    HEAD updated, monotonic revision increments, expected_cursor CAS, watcher events, and eviction RevisionConflict.
    """
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            scene = client.open_scene("mvcc_tray_isolation")
            f1, _ = _render_box_scene_frame(
                "cam_top",
                cam_pos=(0.0, -0.08, 0.90),
                target=(0.0, 0.0, 0.0),
                boxes=(),
                observation_ns=1_000_000_000,
                salt=1,
            )
            r1 = scene.writer.ingest_frames(
                [f1],
                config=IngestConfig(stride=1, enable_clearance_field=False, enable_entity_graph=False),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            cur1 = r1.cursor
            scene.pin_cursor(cur1, label="baseline_plane")

            # Pre-registration query at cur1 -> unknown_region
            pre_before = scene.queries.propose_drop_slots("tray", at_cursor=cur1)
            assert pre_before.status == "unknown_region", pre_before

            # Upsert "tray" on the LEFT side (x in [-0.24, -0.06]) -> must advance revision!
            left_spec = ReceptacleSpec(
                receptacle_id="tray",
                mode="surface",
                bounds_xy_m=(-0.24, -0.06, -0.09, 0.09),
                support_plane_z_m=0.0,
                floor_z_m=0.0,
                rim_z_m=0.0,
            )
            w_left = scene.writer.upsert_receptacle(left_spec, expected_cursor=cur1)
            cur2 = w_left.cursor
            assert cur2.revision == cur1.revision + 1, (cur1, cur2)

            # Upsert SAME "tray" on the RIGHT side (x in [+0.06, +0.24]) -> must advance revision again!
            right_spec = ReceptacleSpec(
                receptacle_id="tray",
                mode="surface",
                bounds_xy_m=(0.06, 0.24, -0.09, 0.09),
                support_plane_z_m=0.0,
                floor_z_m=0.0,
                rim_z_m=0.0,
            )
            w_right = scene.writer.upsert_receptacle(right_spec, expected_cursor=cur2)
            cur3 = w_right.cursor
            assert cur3.revision == cur2.revision + 1, (cur2, cur3)

            # Negative check: pre-registration cursor cur1 STILL cannot see "tray"
            pre_after = scene.queries.propose_drop_slots("tray", at_cursor=cur1)
            assert pre_after.status == "unknown_region", pre_after

            # Positive check: pre-move cursor cur2 STILL returns LEFT slot (x < 0)
            at_left = scene.queries.propose_drop_slots("tray", at_cursor=cur2)
            assert at_left.status == "ok" and len(at_left.slots) >= 1, at_left
            assert float(at_left.slots[0]["drop_xyz_m"][0]) < -0.05, at_left.slots[0]

            # Positive check: HEAD (cur3) returns RIGHT slot (x > 0)
            at_head = scene.queries.propose_drop_slots("tray")
            assert at_head.status == "ok" and len(at_head.slots) >= 1, at_head
            assert at_head.cursor == cur3
            assert float(at_head.slots[0]["drop_xyz_m"][0]) > 0.05, at_head.slots[0]

            # Negative check: stale expected_cursor CAS fails closed without advancing revision or mutating tray
            with pytest.raises(RevisionConflict):
                scene.writer.upsert_receptacle(left_spec, expected_cursor=cur2)
            assert scene.cursor == cur3
            head_still_right = scene.queries.propose_drop_slots("tray", expected_cursor=cur3)
            assert head_still_right.status == "ok"
            assert float(head_still_right.slots[0]["drop_xyz_m"][0]) > 0.05

            # Positive check: watcher sees receptacle changes across cur1 -> cur3
            batch = scene.watcher.changes_since(cur1)
            assert batch.cursor == cur3
            assert not batch.resnapshot_required
            kinds_ids = {(c.kind, c.subject_id) for c in batch.changes}
            assert ("receptacle", "tray") in kinds_ids, kinds_ids

            waited = scene.watcher.wait_for_changes(cur2, timeout_s=0.1)
            assert waited.cursor == cur3
            assert any(c.kind == "receptacle" and c.subject_id == "tray" for c in waited.changes), waited.changes

            # Negative check: evicted historical cursor raises RevisionConflict (both RGB-D pool and SceneStore eviction)
            evict_sc = client.open_scene("mvcc_tray_eviction", max_retained_rgbd_revisions=1)
            fe1, _ = _render_box_scene_frame(
                "cam_top",
                cam_pos=(0.0, -0.08, 0.90),
                target=(0.0, 0.0, 0.0),
                boxes=(),
                observation_ns=1_000_000_000,
                salt=1,
            )
            fe2, _ = _render_box_scene_frame(
                "cam_top",
                cam_pos=(0.0, -0.08, 0.90),
                target=(0.0, 0.0, 0.0),
                boxes=(((-0.02, 0.02, -0.02, 0.02, 0.0, 0.04), (200, 60, 50)),),
                observation_ns=2_000_000_000,
                salt=2,
            )
            e1 = evict_sc.writer.ingest_frames(
                [fe1],
                config=IngestConfig(stride=1, enable_clearance_field=False),
                plane_hint=PlaneHint.horizontal(0.0),
            ).cursor
            e2 = evict_sc.writer.upsert_receptacle(left_spec, expected_cursor=e1).cursor
            e3 = evict_sc.writer.ingest_frames(
                [fe2],
                config=IngestConfig(stride=1, enable_clearance_field=False),
                plane_hint=PlaneHint.horizontal(0.0),
            ).cursor
            assert e3.revision > e2.revision > e1.revision
            # Both e1 and e2 had their backing RGB-D views evicted when e3 arrived under max_retained_rgbd_revisions=1
            with pytest.raises(RevisionConflict):
                evict_sc.queries.propose_drop_slots("tray", at_cursor=e1)
            with pytest.raises(RevisionConflict):
                evict_sc.queries.propose_drop_slots("tray", at_cursor=e2)
            # Latest e3 remains queryable
            assert evict_sc.queries.propose_drop_slots("tray", expected_cursor=e3).status == "ok"

            # SceneStore snapshot-ring & watcher history eviction (> 256 revisions) -> RevisionConflict + resnapshot_required
            for step in range(260):
                evict_sc.writer.update_robot(
                    RobotState(robot_id="default", timestamp_ns=3_000_000_000 + step * 1_000, clock_id="rig_clock")
                )
            with pytest.raises(RevisionConflict):
                evict_sc.queries.snapshot(at_cursor=e2)
            with pytest.raises(RevisionConflict):
                evict_sc.queries.propose_drop_slots("tray", at_cursor=e2)
            evicted_watch = evict_sc.watcher.changes_since(e2)
            assert evicted_watch.resnapshot_required is True, evicted_watch
    finally:
        service.shutdown()


def test_mvcc_fixture_and_bound_entity_revision_isolation_cas_and_watcher() -> None:
    """Verify atomic MVCC revision isolation, CAS expected_cursor, and watcher events for fixtures & bound entities."""
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            scene = client.open_scene("mvcc_fixture_binding")
            drawer_box = ((-0.20, -0.04, -0.18, -0.04, 0.0, 0.09), (145, 115, 85))
            cube_box = ((0.08, 0.14, -0.03, 0.03, 0.0, 0.06), (55, 155, 210))
            f1, _ = _render_box_scene_frame(
                "cam_obs",
                cam_pos=(0.55, -0.12, 0.55),
                target=(0.0, -0.05, 0.04),
                boxes=[drawer_box, cube_box],
                observation_ns=1_000_000_000,
                salt=1,
            )
            cur1 = scene.writer.ingest_frames(
                [f1],
                config=IngestConfig(stride=1, enable_clearance_field=False, enable_entity_graph=False),
                plane_hint=PlaneHint.horizontal(0.0),
            ).cursor
            scene.pin_cursor(cur1, label="pre_reg")

            # Pre-registration: neither fixture nor bound entity exists at cur1
            art_pre = scene.queries.query_articulation("drawer_1", at_cursor=cur1)
            assert art_pre.status == "unavailable", art_pre
            cont_pre = scene.queries.verify(SurfaceContinuityCheck(entity_id="cube_a"), at_cursor=cur1)
            assert cont_pre.status == "unknown", cont_pre

            # Register prismatic fixture -> advances revision to cur2
            drawer_uv = _project_world_to_uv(f1, (-0.04, -0.11, 0.05))
            w_fix = scene.writer.upsert_fixture(
                PrismaticFixtureSpec(
                    fixture_id="drawer_1",
                    camera_id="cam_obs",
                    pixel_uv=drawer_uv,
                    pull_normal_xy=(1.0, 0.0),
                ),
                expected_cursor=cur1,
            )
            cur2 = w_fix.cursor
            assert cur2.revision == cur1.revision + 1

            # Bind entity -> advances revision to cur3
            cube_uv = _project_world_to_uv(f1, (0.11, 0.0, 0.06))
            w_bind = scene.writer.bind_entity(
                "cube_a",
                camera_id="cam_obs",
                pixel_uv=cube_uv,
                expected_cursor=cur2,
            )
            cur3 = w_bind.cursor
            assert cur3.revision == cur2.revision + 1

            # Revision isolation checks:
            # - cur1 STILL sees neither fixture nor bound entity
            assert scene.queries.query_articulation("drawer_1", at_cursor=cur1).status == "unavailable"
            assert scene.queries.verify(SurfaceContinuityCheck(entity_id="cube_a"), at_cursor=cur1).status == "unknown"
            # - cur2 sees fixture ("closed") but NOT bound entity
            art_c2 = scene.queries.query_articulation("drawer_1", at_cursor=cur2)
            assert art_c2.status == "closed", art_c2
            assert scene.queries.verify(SurfaceContinuityCheck(entity_id="cube_a"), at_cursor=cur2).status == "unknown"
            # - cur3 sees BOTH fixture and stationary bound entity
            art_c3 = scene.queries.query_articulation("drawer_1", at_cursor=cur3)
            assert art_c3.status == "closed", art_c3
            cont_c3 = scene.queries.verify(SurfaceContinuityCheck(entity_id="cube_a"), at_cursor=cur3)
            assert cont_c3.status == "stationary" and cont_c3.passed is True, cont_c3

            # Stale expected_cursor CAS rejected cleanly for both upsert_fixture and bind_entity
            with pytest.raises(RevisionConflict):
                scene.writer.upsert_fixture(
                    PrismaticFixtureSpec(
                        fixture_id="drawer_1",
                        camera_id="cam_obs",
                        pixel_uv=drawer_uv,
                        pull_normal_xy=(1.0, 0.0),
                    ),
                    expected_cursor=cur1,
                )
            with pytest.raises(RevisionConflict):
                scene.writer.bind_entity("cube_a", camera_id="cam_obs", pixel_uv=cube_uv, expected_cursor=cur2)
            assert scene.cursor == cur3

            # Watcher reports both fixture and bound_entity changes
            changes = scene.watcher.changes_since(cur1)
            kinds_ids = {(c.kind, c.subject_id) for c in changes.changes}
            assert ("fixture", "drawer_1") in kinds_ids, kinds_ids
            assert ("bound_entity", "cube_a") in kinds_ids, kinds_ids
    finally:
        service.shutdown()


# =============================================================================
# 2. Clearance FK-Camera Sync & Multi-Arm Ownership (Item 2 / Sections 10.3 & 10.4)
# =============================================================================


def test_clearance_fk_sync_prevents_stale_self_masking_and_fails_closed() -> None:
    """Stale, mismatched-clock, or missing-sync RobotState NEVER masks real obstacles (returns blocked),
    fails closed to unknown + reobservation_hint on otherwise clear paths, and returns clear when synced.
    """
    obs_ns = 10_000_000_000
    obstacle_box = ((-0.035, 0.035, -0.035, 0.035, 0.0, 0.12), (210, 60, 50))
    f_obs, _ = _render_box_scene_frame(
        "cam_top",
        cam_pos=(0.0, -0.10, 0.85),
        target=(0.0, 0.0, 0.04),
        boxes=[obstacle_box],
        observation_ns=obs_ns,
        clock_id="rig_clock",
        salt=1,
    )
    cap_over_obstacle = {
        "p0_xyz_m": [0.0, 0.0, 0.01],
        "p1_xyz_m": [0.0, 0.0, 0.13],
        "radius_m": 0.06,
    }
    cap_clear_side = {
        "p0_xyz_m": [-0.22, 0.0, 0.06],
        "p1_xyz_m": [-0.22, 0.0, 0.16],
        "radius_m": 0.025,
    }
    # Sweep across z=0.115 so the capsule directly intersects the observed top surface (z=0.12) of obstacle_box
    hit_path = SweptPathQuery(
        waypoints=((-0.08, 0.0, 0.115), (0.08, 0.0, 0.115)),
        tool_capsule={"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.01], "radius_m": 0.012},
        max_robot_camera_skew_ns=100_000_000,
    )
    clear_path = SweptPathQuery(
        waypoints=((0.12, -0.06, 0.09), (0.12, 0.06, 0.09)),
        tool_capsule={"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.01], "radius_m": 0.012},
        max_robot_camera_skew_ns=100_000_000,
    )

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            # (a) Stale timestamp_ns (500 ms behind RGB-D): MUST NOT mask real obstacle; clear path -> unknown + hint
            sc_stale = client.open_scene("fk_sync_stale")
            sc_stale.writer.ingest_frames(
                [f_obs],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False),
                robot_state=RobotState(
                    robot_id="default",
                    timestamp_ns=obs_ns - 500_000_000,
                    clock_id="rig_clock",
                    link_capsules_world=(cap_over_obstacle,),
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            v_stale_hit = sc_stale.queries.check_clearance(hit_path)
            assert v_stale_hit.status == "blocked", v_stale_hit
            v_stale_clear = sc_stale.queries.check_clearance(clear_path)
            assert v_stale_clear.status == "unknown", v_stale_clear
            assert v_stale_clear.metrics.get("unknown_cause") == "robot_state_unsynchronized", v_stale_clear.metrics
            assert v_stale_clear.reobservation_hint is not None

            # (b) Mismatched clock_id ("other_clock" vs "rig_clock"): MUST NOT mask obstacle; clear path -> unknown + hint
            sc_clk = client.open_scene("fk_sync_clock_mismatch")
            sc_clk.writer.ingest_frames(
                [f_obs],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False),
                robot_state=RobotState(
                    robot_id="default",
                    timestamp_ns=obs_ns,
                    clock_id="other_clock",
                    link_capsules_world=(cap_over_obstacle,),
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            v_clk_hit = sc_clk.queries.check_clearance(hit_path)
            assert v_clk_hit.status == "blocked", v_clk_hit
            v_clk_clear = sc_clk.queries.check_clearance(clear_path)
            assert v_clk_clear.status == "unknown", v_clk_clear
            assert v_clk_clear.metrics.get("unknown_cause") == "robot_state_unsynchronized", v_clk_clear.metrics
            assert v_clk_clear.reobservation_hint is not None

            # (c) Async update_robot omitting timestamp_ns/clock_id: MUST NOT mask obstacle; clear path -> unknown + hint
            sc_missing = client.open_scene("fk_sync_missing_meta")
            sc_missing.writer.ingest_frames(
                [f_obs],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            sc_missing.writer.update_robot(
                RobotState(
                    robot_id="default",
                    timestamp_ns=None,
                    clock_id=None,
                    link_capsules_world=(cap_over_obstacle,),
                )
            )
            v_miss_hit = sc_missing.queries.check_clearance(hit_path)
            assert v_miss_hit.status == "blocked", v_miss_hit
            v_miss_clear = sc_missing.queries.check_clearance(clear_path)
            assert v_miss_clear.status == "unknown", v_miss_clear
            assert v_miss_clear.metrics.get("unknown_cause") == "robot_state_unsynchronized", v_miss_clear.metrics
            assert v_miss_clear.reobservation_hint is not None

            # (d) Positive control: synced FK (matching clock + within skew tolerance) on clear trajectory -> clear!
            sc_ok = client.open_scene("fk_sync_ok")
            sc_ok.writer.ingest_frames(
                [f_obs],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False),
                robot_state=RobotState(
                    robot_id="default",
                    timestamp_ns=obs_ns + 5_000_000,  # 5 ms skew <= 100 ms
                    clock_id="rig_clock",
                    link_capsules_world=(cap_clear_side,),
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            v_ok_clear = sc_ok.queries.check_clearance(clear_path)
            assert v_ok_clear.status == "clear", v_ok_clear
            sync_info = v_ok_clear.metrics.get("robot_sync_status", {}).get("default", {})
            assert sync_info.get("status") == "synchronized", v_ok_clear.metrics
            assert sync_info.get("skew_ns") == 5_000_000, sync_info
    finally:
        service.shutdown()


def test_clearance_bimanual_ownership_collision_payload_missing_geom_and_clear() -> None:
    """WholeArmTrajectoryQuery separates depth self-masking from analytic sibling-arm & sibling-payload
    collision obstacles, blocks on confirmed cross-arm/cross-payload collisions, fails closed to unknown
    when sibling arm or payload geometry is missing, and returns clear for collision-free synced motion.
    """
    obs_ns = 20_000_000_000
    bimanual_spec = RobotSpec(
        robot_id="bimanual",
        effectors={
            "left": EffectorSpec(max_jaw_width_m=0.08),
            "right": EffectorSpec(max_jaw_width_m=0.08),
        },
    )
    left_cap_init = {"p0_xyz_m": [-0.04, -0.16, 0.08], "p1_xyz_m": [0.04, -0.16, 0.08], "radius_m": 0.025}
    right_cap_live = {"p0_xyz_m": [-0.04, 0.16, 0.08], "p1_xyz_m": [0.04, 0.16, 0.08], "radius_m": 0.025}

    # Right arm's held payload sits at (0.0, 0.06, 0.065) while right arm link sits at y=+0.16
    payload_box = ((-0.025, 0.025, 0.035, 0.085, 0.035, 0.095), (45, 165, 220))
    f_clean, _ = _render_box_scene_frame(
        "cam_top",
        cam_pos=(0.0, -0.10, 0.90),
        target=(0.0, 0.0, 0.04),
        boxes=(),
        observation_ns=obs_ns,
        clock_id="rig_clock",
        salt=1,
    )
    f_payload, wp_payload = _render_box_scene_frame(
        "cam_top",
        cam_pos=(0.0, -0.10, 0.90),
        target=(0.0, 0.0, 0.04),
        boxes=[payload_box],
        observation_ns=obs_ns,
        clock_id="rig_clock",
        salt=2,
    )
    payload_mask = (
        (wp_payload[..., 0] > -0.026)
        & (wp_payload[..., 0] < 0.026)
        & (wp_payload[..., 1] > 0.034)
        & (wp_payload[..., 1] < 0.086)
        & (wp_payload[..., 2] > 0.030)
    )

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            # 1. Synced collision-free trajectory + confirmed cross-arm collision
            sc = client.open_scene("bimanual_arm_ownership", robot=bimanual_spec)
            sc.writer.ingest_frames(
                [f_clean],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False),
                robot_state=RobotState(
                    robot_id="bimanual",
                    timestamp_ns=obs_ns,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(left_cap_init,)),
                        "right": EffectorState(link_capsules_world=(right_cap_live,)),
                    },
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )

            # (a) Positive: collision-free left-arm trajectory along y=-0.16 -> clear + explicit ownership separation
            clear_q = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.04, -0.16, 0.09], "p1_xyz_m": [0.04, -0.16, 0.09], "radius_m": 0.02},),
                    ({"p0_xyz_m": [-0.04, -0.10, 0.09], "p1_xyz_m": [0.04, -0.10, 0.09], "radius_m": 0.02},),
                ),
                max_robot_camera_skew_ns=100_000_000,
            )
            v_clear = sc.queries.check_clearance(clear_q, robot_id="bimanual", effector_id="left")
            assert v_clear.status == "clear", v_clear
            own = v_clear.metrics.get("capsule_ownership", {})
            assert own.get("depth_self_mask_capsule_count", 0) >= 1, own
            assert own.get("collision_obstacle_capsule_count", 0) >= 1, own
            assert "robot:bimanual:right" in own.get("collision_obstacle_owners", {}), own
            assert "robot:bimanual:left" not in own.get("collision_obstacle_owners", {}), own
            assert "bimanual:right" in own.get("sibling_arms", ()), own

            # (b) Negative: left arm sweeps into sibling right arm at y=+0.16 -> blocked!
            collide_arm_q = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.04, -0.10, 0.08], "p1_xyz_m": [0.04, -0.10, 0.08], "radius_m": 0.02},),
                    ({"p0_xyz_m": [-0.04, 0.16, 0.08], "p1_xyz_m": [0.04, 0.16, 0.08], "radius_m": 0.02},),
                ),
                max_robot_camera_skew_ns=100_000_000,
            )
            v_hit_arm = sc.queries.check_clearance(collide_arm_q, robot_id="bimanual", effector_id="left")
            assert v_hit_arm.status == "blocked", v_hit_arm
            assert v_hit_arm.reason == "whole_arm_collision_with_sibling_robot", v_hit_arm
            assert v_hit_arm.blocking_entity_id == "robot:bimanual:right", v_hit_arm

            # (c) Negative: missing sibling arm geometry -> unknown + actionable reobservation_hint
            sc_miss_arm = client.open_scene("bimanual_missing_sibling_arm", robot=bimanual_spec)
            sc_miss_arm.writer.ingest_frames(
                [f_clean],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False),
                robot_state=RobotState(
                    robot_id="bimanual",
                    timestamp_ns=obs_ns,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(left_cap_init,)),
                        # right arm link_capsules_world intentionally omitted!
                        "right": EffectorState(),
                    },
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            v_miss_arm = sc_miss_arm.queries.check_clearance(clear_q, robot_id="bimanual", effector_id="left")
            assert v_miss_arm.status == "unknown", v_miss_arm
            assert v_miss_arm.metrics.get("unknown_cause") == "missing_sibling_robot_geometry", v_miss_arm.metrics
            assert v_miss_arm.reobservation_hint is not None

            # 2. Sibling held payload collision -> blocked; missing sibling held payload OBB -> unknown
            sc_pay = client.open_scene("bimanual_sibling_payload", robot=bimanual_spec)
            sc_pay.writer.ingest_frames(
                [f_payload],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=True),
                mask_hints=[
                    EntityMaskHint2D(
                        camera_id="cam_top",
                        mask_bool_hw=payload_mask,
                        hint_id="h_payload",
                        source_id="test_seg",
                        entity_id_hint="cube_right",
                    )
                ],
                robot_state=RobotState(
                    robot_id="bimanual",
                    timestamp_ns=obs_ns,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(left_cap_init,)),
                        "right": EffectorState(
                            link_capsules_world=(right_cap_live,),
                            held_entity_id="cube_right",
                        ),
                    },
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            # Exclude cube_right from depth voxels so we explicitly verify analytic sibling-payload OBB ownership!
            hit_payload_q = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.03, -0.10, 0.07], "p1_xyz_m": [0.03, -0.10, 0.07], "radius_m": 0.02},),
                    ({"p0_xyz_m": [-0.03, 0.06, 0.07], "p1_xyz_m": [0.03, 0.06, 0.07], "radius_m": 0.02},),
                ),
                exclude_entity_ids=("cube_right",),
                max_robot_camera_skew_ns=100_000_000,
            )
            v_hit_pay = sc_pay.queries.check_clearance(hit_payload_q, robot_id="bimanual", effector_id="left")
            assert v_hit_pay.status == "blocked", v_hit_pay
            assert v_hit_pay.reason == "whole_arm_collision_with_sibling_payload", v_hit_pay
            assert v_hit_pay.blocking_entity_id == "cube_right", v_hit_pay
            assert "cube_right" in v_hit_pay.metrics.get("capsule_ownership", {}).get(
                "collision_obstacle_payload_entity_ids", ()
            )

            # Negative: sibling holds an entity with NO observed 3D OBB -> fail closed unknown + hint
            sc_pay.writer.update_entity("ghost_payload", HoldEntity(robot_id="bimanual", effector_id="right"))
            v_miss_pay = sc_pay.queries.check_clearance(clear_q, robot_id="bimanual", effector_id="left")
            assert v_miss_pay.status == "unknown", v_miss_pay
            assert v_miss_pay.metrics.get("unknown_cause") == "missing_sibling_robot_geometry", v_miss_pay.metrics
            assert v_miss_pay.reobservation_hint is not None
    finally:
        service.shutdown()


# =============================================================================
# 3. Contact Candidates: Opaque IDs, Explicit Priors & Pure-Geometry Top-K (Item 3 / Sections 10.5 & 10.6)
# =============================================================================


def test_propose_contacts_opaque_entity_id_invariance_and_explicit_prior_opt_in() -> None:
    """Changing opaque entity_id ('ent_001' vs 'alphabet soup' vs 'red mug') NEVER changes geometric
    contact proposals; category priors apply ONLY when explicitly provided via prior_label_or_spec_id / prior_spec.
    """
    tall_bottle = ((-0.025, 0.025, -0.025, 0.025, 0.0, 0.165), (185, 40, 40))
    frame, wp = _render_box_scene_frame(
        "cam_front",
        cam_pos=(0.60, 0.0, 0.55),
        target=(0.0, 0.0, 0.07),
        boxes=[tall_bottle],
        observation_ns=1_000_000_000,
        salt=1,
    )
    bottle_mask = (
        (wp[..., 0] > -0.026)
        & (wp[..., 0] < 0.026)
        & (wp[..., 1] > -0.026)
        & (wp[..., 1] < 0.026)
        & (wp[..., 2] > 0.015)
    )
    uv = _project_world_to_uv(frame, (0.025, 0.0, 0.12))

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            results = {}
            for idx, eid in enumerate(("ent_opaque_001", "alphabet soup", "red mug")):
                sc = client.open_scene(f"opaque_id_{idx}")
                sc.writer.ingest_frames(
                    [frame],
                    config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=True),
                    mask_hints=[
                        EntityMaskHint2D(
                            camera_id="cam_front",
                            mask_bool_hw=bottle_mask,
                            hint_id=f"m_{idx}",
                            source_id="test_seg",
                            entity_id_hint=eid,
                        )
                    ],
                    plane_hint=PlaneHint.horizontal(0.0),
                )
                sc.writer.bind_entity(eid, camera_id="cam_front", pixel_uv=uv)
                res = sc.queries.propose_contacts(
                    eid,
                    gripper_override=GripperSpec(max_jaw_width_m=0.085),
                    support_plane_z_m=0.0,
                )
                assert res.status == "ready", (eid, res)
                assert len(res.candidates) >= 1, (eid, res)
                assert res.metrics.get("prior_consistency_status", "no_prior") in ("no_prior", None)
                results[eid] = res

            # Positive invariance check: identical status, candidate count, and top grasp pose across opaque IDs
            ref = results["ent_opaque_001"]
            ref_pose = np.asarray(ref.best_candidate["grasp_pose_4x4"], dtype=np.float64)
            for other_id in ("alphabet soup", "red mug"):
                other = results[other_id]
                assert other.status == ref.status
                assert len(other.candidates) == len(ref.candidates)
                other_pose = np.asarray(other.best_candidate["grasp_pose_4x4"], dtype=np.float64)
                assert np.allclose(other_pose, ref_pose, atol=1e-5), (other_id, other_pose, ref_pose)
                assert math.isclose(
                    float(other.best_candidate["required_jaw_width_m"]),
                    float(ref.best_candidate["required_jaw_width_m"]),
                    abs_tol=1e-5,
                )

            # Explicit opt-in prior via prior_label_or_spec_id catches height contradiction -> unknown + hint
            sc_exp = client.scene("opaque_id_0")
            bad_label = sc_exp.queries.propose_contacts(
                "ent_opaque_001",
                prior_label_or_spec_id="alphabet soup",
                gripper_override=GripperSpec(max_jaw_width_m=0.085),
                support_plane_z_m=0.0,
            )
            assert bad_label.status == "unknown", bad_label
            assert bad_label.reobservation_hint is not None
            assert "prior" in str(bad_label.reason).lower(), bad_label.reason

            # Explicit opt-in custom prior_spec dict also enforces strict physical check
            bad_spec = sc_exp.queries.propose_contacts(
                "ent_opaque_001",
                prior_spec={
                    "spec_id": "flat_coaster",
                    "height_range_m": [0.004, 0.020],
                    "constraint_strength": "strict",
                },
                gripper_override=GripperSpec(max_jaw_width_m=0.085),
                support_plane_z_m=0.0,
            )
            assert bad_spec.status == "unknown", bad_spec
            assert bad_spec.reobservation_hint is not None
    finally:
        service.shutdown()


def test_propose_contacts_coarse_reach_non_censoring_and_geometric_rejections() -> None:
    """Changing coarse r_vertical_max_m NEVER prunes valid geometric candidates to empty or asserts unreachable;
    true geometric rejections (jaw-width overflow, neighbor obstacle blockage) remain strictly enforced.
    """
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            # 1. Graspable 5 cm cube at (0.45, 0.0): changing coarse r_vertical_max_m keeps valid Top-K!
            cube = ((0.425, 0.475, -0.025, 0.025, 0.0, 0.055), (200, 80, 60))
            f_cube, _ = _render_box_scene_frame(
                "cam_cube",
                cam_pos=(0.45, -0.22, 0.60),
                target=(0.45, 0.0, 0.03),
                boxes=[cube],
                width=220,
                height=180,
                fx=280.0,
                fy=280.0,
                observation_ns=1_000_000_000,
                salt=1,
            )
            sc_cube = client.open_scene("coarse_reach_non_censor")
            sc_cube.writer.ingest_frames(
                [f_cube],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            eids = list(sc_cube.queries.entities().entity_states_3d.keys())
            assert len(eids) >= 1
            cube_eid = eids[0]

            # Generous radius -> vertical_center
            res_wide = sc_cube.queries.propose_contacts(
                cube_eid,
                gripper_override=GripperSpec(max_jaw_width_m=0.085, wrist_to_tcp_m=0.12),
                reach_override=ReachCapabilitySpec(base_xy_m=(0.0, 0.0), r_vertical_max_m=0.80),
                support_plane_z_m=0.0,
            )
            assert res_wide.status == "ready" and len(res_wide.candidates) >= 1, res_wide
            assert res_wide.best_candidate["reach_mode"] == "vertical_center"

            # Very small coarse radius + zero tilt -> STILL ready (NEVER unreachable or empty!)
            res_tight = sc_cube.queries.propose_contacts(
                cube_eid,
                gripper_override=GripperSpec(max_jaw_width_m=0.085, wrist_to_tcp_m=0.12),
                reach_override=ReachCapabilitySpec(
                    base_xy_m=(0.0, 0.0),
                    r_vertical_max_m=0.15,
                    max_approach_tilt_rad=0.0,
                ),
                include_grasp_geometry=True,
                support_plane_z_m=0.0,
            )
            assert res_tight.status == "ready", res_tight
            assert len(res_tight.candidates) >= 1, res_tight
            assert all(c["reach_mode"] == "outside_coarse_reach" for c in res_tight.candidates), res_tight.candidates
            assert res_tight.metrics.get("filtered_out_by_reach_count") == 0
            assert res_tight.grasp_geometry is not None and res_tight.grasp_geometry["status"] == "ready"
            assert res_tight.grasp_geometry["reach_mode"] == "outside_coarse_reach"

            # 2. Negative geometric rejection: oversized 14 cm block exceeds 8 cm jaw width -> insufficient_grasp_geometry
            big_box = ((-0.07, 0.07, -0.07, 0.07, 0.0, 0.06), (60, 130, 210))
            f_big, _ = _render_box_scene_frame(
                "cam_big",
                cam_pos=(0.0, -0.04, 0.65),
                target=(0.0, 0.0, 0.03),
                boxes=[big_box],
                observation_ns=2_000_000_000,
                salt=2,
            )
            sc_big = client.open_scene("geom_reject_jaw_width")
            sc_big.writer.ingest_frames(
                [f_big],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            big_eid = next(iter(sc_big.queries.entities().entity_states_3d.keys()))
            res_big = sc_big.queries.propose_contacts(
                big_eid,
                contact_mode="antipodal",
                gripper_override=GripperSpec(max_jaw_width_m=0.080),
                reach_override=ReachCapabilitySpec(base_xy_m=(-0.5, 0.0), r_vertical_max_m=0.15, max_approach_tilt_rad=0.0),
                support_plane_z_m=0.0,
            )
            assert res_big.status == "insufficient_grasp_geometry", res_big
            assert res_big.candidates == ()
            assert res_big.ungraspable_exceeds_jaw_width is True

            # 3. Negative geometric rejection: target cube tightly boxed on all 4 sides by tall neighbors -> blocked!
            target_cube = ((-0.020, 0.020, -0.020, 0.020, 0.0, 0.045), (210, 60, 50))
            walls = [
                ((-0.070, -0.025, -0.070, 0.070, 0.0, 0.110), (130, 130, 130)),  # -X wall (5 mm gap)
                ((0.025, 0.070, -0.070, 0.070, 0.0, 0.110), (130, 130, 130)),   # +X wall (5 mm gap)
                ((-0.025, 0.025, -0.070, -0.025, 0.0, 0.110), (130, 130, 130)),  # -Y wall (5 mm gap)
                ((-0.025, 0.025, 0.025, 0.070, 0.0, 0.110), (130, 130, 130)),    # +Y wall (5 mm gap)
            ]
            f_blk, wp_blk = _render_box_scene_frame(
                "cam_blk",
                cam_pos=(0.0, -0.02, 0.70),
                target=(0.0, 0.0, 0.04),
                boxes=[target_cube, *walls],
                width=220,
                height=180,
                fx=280.0,
                fy=280.0,
                observation_ns=3_000_000_000,
                salt=3,
            )
            tgt_mask = (
                (wp_blk[..., 0] > -0.0205)
                & (wp_blk[..., 0] < 0.0205)
                & (wp_blk[..., 1] > -0.0205)
                & (wp_blk[..., 1] < 0.0205)
                & (wp_blk[..., 2] > 0.020)
                & (wp_blk[..., 2] < 0.055)
            )
            sc_blk = client.open_scene("geom_reject_neighbors")
            sc_blk.writer.ingest_frames(
                [f_blk],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=True),
                mask_hints=[
                    EntityMaskHint2D(
                        camera_id="cam_blk",
                        mask_bool_hw=tgt_mask,
                        hint_id="h_tgt",
                        source_id="test_seg",
                        entity_id_hint="boxed_cube",
                    )
                ],
                plane_hint=PlaneHint.horizontal(0.0),
            )
            res_blk = sc_blk.queries.propose_contacts(
                "boxed_cube",
                gripper_override=GripperSpec(max_jaw_width_m=0.085, finger_thickness_m=0.015),
                support_plane_z_m=0.0,
            )
            assert res_blk.status == "blocked", res_blk
            assert res_blk.candidates == ()
            assert "neighbor" in str(res_blk.reason).lower(), res_blk.reason
    finally:
        service.shutdown()


def test_clearance_multi_robot_and_explicit_self_mask_vs_obstacle_ownership() -> None:
    """Verify multi-robot (arm_left vs arm_right) sibling collision/sync handling and explicit
    WholeArmTrajectoryQuery depth_self_mask_capsules vs obstacle_capsules_world ownership separation.
    """
    obs_ns = 30_000_000_000
    f_clean, _ = _render_box_scene_frame(
        "cam_top",
        cam_pos=(0.0, -0.10, 0.90),
        target=(0.0, 0.0, 0.04),
        boxes=(),
        observation_ns=obs_ns,
        clock_id="rig_clock",
        salt=7,
    )
    left_cap = {"p0_xyz_m": [-0.04, -0.15, 0.09], "p1_xyz_m": [0.04, -0.15, 0.09], "radius_m": 0.022}
    right_cap = {"p0_xyz_m": [-0.04, 0.15, 0.09], "p1_xyz_m": [0.04, 0.15, 0.09], "radius_m": 0.022}

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            sc = client.open_scene("multi_robot_ownership")
            sc.writer.upsert_robot(RobotSpec(robot_id="arm_left", effectors={"default": EffectorSpec(max_jaw_width_m=0.08)}))
            sc.writer.upsert_robot(RobotSpec(robot_id="arm_right", effectors={"default": EffectorSpec(max_jaw_width_m=0.08)}))
            sc.writer.ingest_frames(
                [f_clean],
                config=IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False),
                robot_state=RobotState(
                    robot_id="arm_left",
                    timestamp_ns=obs_ns,
                    clock_id="rig_clock",
                    link_capsules_world=(left_cap,),
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            sc.writer.update_robot(
                RobotState(
                    robot_id="arm_right",
                    timestamp_ns=obs_ns,
                    clock_id="rig_clock",
                    link_capsules_world=(right_cap,),
                )
            )

            # 1. Clear arm_left trajectory stays clear and reports arm_right as analytic obstacle (NOT self-mask)
            q_clear = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.04, -0.15, 0.09], "p1_xyz_m": [0.04, -0.15, 0.09], "radius_m": 0.02},),
                    ({"p0_xyz_m": [-0.04, -0.08, 0.09], "p1_xyz_m": [0.04, -0.08, 0.09], "radius_m": 0.02},),
                ),
            )
            v_clear = sc.queries.check_clearance(q_clear, robot_id="arm_left")
            assert v_clear.status == "clear", v_clear
            own = v_clear.metrics.get("capsule_ownership", {})
            assert own.get("depth_self_mask_capsule_count") == 1, own
            assert own.get("collision_obstacle_capsule_count") == 1, own
            assert "robot:arm_right:default" in own.get("collision_obstacle_owners", {}), own

            # 2. arm_left colliding with arm_right -> blocked
            q_hit = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.04, -0.08, 0.09], "p1_xyz_m": [0.04, -0.08, 0.09], "radius_m": 0.02},),
                    ({"p0_xyz_m": [-0.04, 0.15, 0.09], "p1_xyz_m": [0.04, 0.15, 0.09], "radius_m": 0.02},),
                ),
            )
            v_hit = sc.queries.check_clearance(q_hit, robot_id="arm_left")
            assert v_hit.status == "blocked", v_hit
            assert v_hit.reason == "whole_arm_collision_with_sibling_robot", v_hit
            assert v_hit.blocking_entity_id == "robot:arm_right:default", v_hit

            # 3. Explicit depth_self_mask_capsules vs obstacle_capsules_world overrides are strictly separated
            explicit_obstacle = {"p0_xyz_m": [-0.04, -0.08, 0.09], "p1_xyz_m": [0.04, -0.08, 0.09], "radius_m": 0.02}
            q_explicit_hit = WholeArmTrajectoryQuery(
                link_capsule_frames=q_clear.link_capsule_frames,
                depth_self_mask_capsules=(left_cap,),
                obstacle_capsules_world=(explicit_obstacle,),
                check_sibling_arms=False,
            )
            v_exp_hit = sc.queries.check_clearance(q_explicit_hit, robot_id="arm_left")
            assert v_exp_hit.status == "blocked", v_exp_hit
            assert v_exp_hit.reason == "whole_arm_collision_with_sibling_robot", v_exp_hit
            exp_own = v_exp_hit.metrics.get("capsule_ownership", {})
            assert exp_own.get("depth_self_mask_source") == "explicit_query", exp_own
            assert exp_own.get("depth_self_mask_capsule_count") == 1, exp_own
            assert exp_own.get("collision_obstacle_capsule_count") == 1, exp_own
            assert "obstacle_capsule:0" in exp_own.get("collision_obstacle_owners", {}), exp_own

            # 4. Sibling arm_right becomes stale -> clear arm_left trajectory fails closed to unknown + hint
            sc.writer.update_robot(
                RobotState(
                    robot_id="arm_right",
                    timestamp_ns=obs_ns - 900_000_000,
                    clock_id="rig_clock",
                    link_capsules_world=(right_cap,),
                )
            )
            v_sib_stale = sc.queries.check_clearance(q_clear, robot_id="arm_left")
            assert v_sib_stale.status == "unknown", v_sib_stale
            assert v_sib_stale.metrics.get("unknown_cause") == "robot_state_unsynchronized", v_sib_stale.metrics
            assert v_sib_stale.reobservation_hint is not None
    finally:
        service.shutdown()


def test_clearance_partial_update_preserves_stale_sibling_fk_until_refreshed() -> None:
    """Partial update_robot refreshing only left arm MUST preserve right arm's historical timestamp
    so whole-arm clearance stays unknown until right arm FK is also refreshed to the new camera time.
    """
    from dataclasses import replace as _dc_replace

    t0 = 10_000_000_000
    t1 = t0 + 2_000_000_000
    cfg = IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False)
    cap_l = {"p0_xyz_m": [-0.04, -0.15, 0.09], "p1_xyz_m": [0.04, -0.15, 0.09], "radius_m": 0.02}
    cap_r = {"p0_xyz_m": [-0.04, 0.16, 0.09], "p1_xyz_m": [0.04, 0.16, 0.09], "radius_m": 0.02}
    f0, _ = _render_box_scene_frame(
        "cam_front",
        cam_pos=(0.0, -0.10, 0.90),
        target=(0.0, 0.0, 0.04),
        boxes=(),
        observation_ns=t0,
        clock_id="rig_clock",
        observation_id="obs_t0",
    )
    f1 = _dc_replace(f0, observation_ns=t1, observation_id="obs_t1")
    q_left = WholeArmTrajectoryQuery(
        link_capsule_frames=(
            ({"p0_xyz_m": [-0.04, -0.14, 0.09], "p1_xyz_m": [0.04, -0.14, 0.09], "radius_m": 0.02},),
            ({"p0_xyz_m": [-0.04, -0.08, 0.09], "p1_xyz_m": [0.04, -0.08, 0.09], "radius_m": 0.02},),
        )
    )

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            sc = client.open_scene(
                "partial_fk_timestamp",
                robot=RobotSpec("pair", effectors={"left": EffectorSpec(), "right": EffectorSpec()}),
            )
            sc.writer.ingest_frames(
                [f0],
                config=cfg,
                plane_hint=PlaneHint.horizontal(0.0),
                robot_state=RobotState(
                    robot_id="pair",
                    timestamp_ns=t0,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(cap_l,)),
                        "right": EffectorState(link_capsules_world=(cap_r,)),
                    },
                ),
            )
            # Advance camera to t1 = 12s -> both arms stale -> unknown
            sc.writer.ingest_frames([f1], config=cfg, plane_hint=PlaneHint.horizontal(0.0))
            v_both_stale = sc.queries.check_clearance(q_left, robot_id="pair", effector_id="left")
            assert v_both_stale.status == "unknown", v_both_stale
            assert v_both_stale.metrics.get("unknown_cause") == "robot_state_unsynchronized"
            sync_both = v_both_stale.metrics["robot_sync_status"]["pair"]
            assert sync_both["status"] == "stale" and sync_both["skew_ns"] == 2_000_000_000
            assert set(sync_both.get("stale_components", ())) == {"left", "right"}

            # Partial update refreshing ONLY left arm at t1 -> right arm remains 10s -> MUST stay unknown!
            sc.writer.update_robot(
                RobotState(
                    robot_id="pair",
                    timestamp_ns=t1,
                    clock_id="rig_clock",
                    effectors={"left": EffectorState(link_capsules_world=(cap_l,))},
                )
            )
            v_partial = sc.queries.check_clearance(q_left, robot_id="pair", effector_id="left")
            assert v_partial.status == "unknown", v_partial
            assert v_partial.metrics.get("unknown_cause") == "robot_state_unsynchronized"
            assert v_partial.reobservation_hint is not None
            sync_part = v_partial.metrics["robot_sync_status"]["pair"]
            assert sync_part["status"] == "stale" and sync_part["skew_ns"] == 2_000_000_000
            assert list(sync_part.get("stale_components", ())) == ["right"]
            assert sync_part["effectors"]["left"]["status"] == "synchronized"
            assert sync_part["effectors"]["right"]["status"] == "stale"

            # Non-capsule update on right arm (jaw_width_m only at t1) MUST NOT forge fresh right capsules!
            sc.writer.update_robot(
                RobotState(
                    robot_id="pair",
                    timestamp_ns=t1,
                    clock_id="rig_clock",
                    effectors={"right": EffectorState(jaw_width_m=0.05)},
                )
            )
            v_jaw_only = sc.queries.check_clearance(q_left, robot_id="pair", effector_id="left")
            assert v_jaw_only.status == "unknown", v_jaw_only
            assert v_jaw_only.metrics.get("unknown_cause") == "robot_state_unsynchronized"

            # Positive control: refreshing right arm capsules at t1 -> BOTH synchronized -> clear!
            sc.writer.update_robot(
                RobotState(
                    robot_id="pair",
                    timestamp_ns=t1,
                    clock_id="rig_clock",
                    effectors={"right": EffectorState(link_capsules_world=(cap_r,))},
                )
            )
            v_refreshed = sc.queries.check_clearance(q_left, robot_id="pair", effector_id="left")
            assert v_refreshed.status == "clear", v_refreshed
            sync_ok = v_refreshed.metrics["robot_sync_status"]["pair"]
            assert sync_ok["status"] == "synchronized" and sync_ok["skew_ns"] == 0
    finally:
        service.shutdown()


def test_clearance_untagged_multi_arm_capsules_fail_closed_and_preserve_attributed_blocked() -> None:
    """Untagged top-level capsules on a multi-arm robot MUST fail closed to unknown (never clear),
    tagging them as effector_id='right' or owner_role='base' enables collision checks, and
    confirmed collisions with attributed sibling obstacles strictly dominate unknown.
    """
    t0 = 10_000_000_000
    cfg = IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False)
    cap_l = {"p0_xyz_m": [-0.04, -0.15, 0.09], "p1_xyz_m": [0.04, -0.15, 0.09], "radius_m": 0.02}
    cap_r = {"p0_xyz_m": [-0.04, 0.16, 0.09], "p1_xyz_m": [0.04, 0.16, 0.09], "radius_m": 0.02}
    extra_cap = {"p0_xyz_m": [-0.04, -0.08, 0.09], "p1_xyz_m": [0.04, -0.08, 0.09], "radius_m": 0.02}
    f0, _ = _render_box_scene_frame(
        "cam_front",
        cam_pos=(0.0, -0.10, 0.90),
        target=(0.0, 0.0, 0.04),
        boxes=(),
        observation_ns=t0,
        clock_id="rig_clock",
        salt=11,
    )
    q_extra = WholeArmTrajectoryQuery(
        link_capsule_frames=(
            ({"p0_xyz_m": [-0.04, -0.14, 0.09], "p1_xyz_m": [0.04, -0.14, 0.09], "radius_m": 0.02},),
            ({"p0_xyz_m": [-0.04, -0.08, 0.09], "p1_xyz_m": [0.04, -0.08, 0.09], "radius_m": 0.02},),
        )
    )
    q_hit_right = WholeArmTrajectoryQuery(
        link_capsule_frames=(
            ({"p0_xyz_m": [-0.04, -0.14, 0.09], "p1_xyz_m": [0.04, -0.14, 0.09], "radius_m": 0.02},),
            ({"p0_xyz_m": [-0.04, 0.16, 0.09], "p1_xyz_m": [0.04, 0.16, 0.09], "radius_m": 0.02},),
        )
    )
    q_clear_far = WholeArmTrajectoryQuery(
        link_capsule_frames=(
            ({"p0_xyz_m": [-0.04, -0.16, 0.09], "p1_xyz_m": [0.04, -0.16, 0.09], "radius_m": 0.02},),
            ({"p0_xyz_m": [-0.04, -0.14, 0.09], "p1_xyz_m": [0.04, -0.14, 0.09], "radius_m": 0.02},),
        )
    )

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            # 1. Untagged top-level extra capsule alongside attributed left & right -> fails closed unknown!
            sc_mix = client.open_scene(
                "untagged_mix",
                robot=RobotSpec("pair", effectors={"left": EffectorSpec(), "right": EffectorSpec()}),
            )
            sc_mix.writer.ingest_frames(
                [f0],
                config=cfg,
                plane_hint=PlaneHint.horizontal(0.0),
                robot_state=RobotState(
                    robot_id="pair",
                    timestamp_ns=t0,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(cap_l,)),
                        "right": EffectorState(link_capsules_world=(cap_r,)),
                    },
                    link_capsules_world=(extra_cap,),
                ),
            )
            v_mix = sc_mix.queries.check_clearance(q_extra, robot_id="pair", effector_id="left")
            assert v_mix.status == "unknown", v_mix
            assert v_mix.reason == "unattributed_multi_arm_robot_capsules", v_mix
            assert v_mix.metrics.get("unknown_cause") == "missing_sibling_robot_geometry"
            assert v_mix.reobservation_hint is not None
            assert dict(v_mix.metrics["capsule_ownership"]["untagged_capsule_counts"]) == {"pair": 1}

            # 2. Attributed collision priority preserved even when an untagged capsule is also present -> blocked!
            v_prio = sc_mix.queries.check_clearance(q_hit_right, robot_id="pair", effector_id="left")
            assert v_prio.status == "blocked", v_prio
            assert v_prio.reason == "whole_arm_collision_with_sibling_robot"
            assert v_prio.blocking_entity_id == "robot:pair:right"

            # 3. Same extra capsule tagged effector_id='right' -> blocked as robot:pair:right (2 obstacle capsules)
            sc_tag = client.open_scene(
                "tagged_right",
                robot=RobotSpec("pair", effectors={"left": EffectorSpec(), "right": EffectorSpec()}),
            )
            sc_tag.writer.ingest_frames(
                [f0],
                config=cfg,
                plane_hint=PlaneHint.horizontal(0.0),
                robot_state=RobotState(
                    robot_id="pair",
                    timestamp_ns=t0,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(cap_l,)),
                        "right": EffectorState(link_capsules_world=(cap_r,)),
                    },
                    link_capsules_world=({**extra_cap, "effector_id": "right"},),
                ),
            )
            v_tag = sc_tag.queries.check_clearance(q_extra, robot_id="pair", effector_id="left")
            assert v_tag.status == "blocked", v_tag
            assert v_tag.reason == "whole_arm_collision_with_sibling_robot"
            assert v_tag.blocking_entity_id == "robot:pair:right"
            assert v_tag.metrics["capsule_ownership"]["collision_obstacle_capsule_count"] == 2

            # 4. Same extra capsule tagged owner_role='base' -> obstacle when hit, clear when avoided!
            sc_base = client.open_scene(
                "tagged_base",
                robot=RobotSpec("pair", effectors={"left": EffectorSpec(), "right": EffectorSpec()}),
            )
            sc_base.writer.ingest_frames(
                [f0],
                config=cfg,
                plane_hint=PlaneHint.horizontal(0.0),
                robot_state=RobotState(
                    robot_id="pair",
                    timestamp_ns=t0,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(cap_l,)),
                        "right": EffectorState(link_capsules_world=(cap_r,)),
                    },
                    link_capsules_world=({**extra_cap, "owner_role": "base"},),
                ),
            )
            v_base_hit = sc_base.queries.check_clearance(q_extra, robot_id="pair", effector_id="left")
            assert v_base_hit.status == "blocked" and v_base_hit.blocking_entity_id == "robot:pair:base"
            v_base_clear = sc_base.queries.check_clearance(q_clear_far, robot_id="pair", effector_id="left")
            assert v_base_clear.status == "clear", v_base_clear
    finally:
        service.shutdown()


def test_clearance_continuous_segment_prevents_midpoint_tunneling_and_fails_closed_when_unproven() -> None:
    """Continuous 1-Lipschitz verification catches thin-capsule intersections between default step_m=0.025
    endpoints, proves genuinely clear near-miss passes clear, and fails closed to unknown when near-grazing
    clearance cannot be mathematically proven within bisection tolerance.
    """
    t0 = 10_000_000_000
    cfg = IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=False)
    cap_l_init = {"p0_xyz_m": [-0.04, -0.15, 0.09], "p1_xyz_m": [0.04, -0.15, 0.09], "radius_m": 0.02}
    thin_right = {"p0_xyz_m": [-0.04, 0.0, 0.09], "p1_xyz_m": [0.04, 0.0, 0.09], "radius_m": 0.001}
    f0, _ = _render_box_scene_frame(
        "cam_front",
        cam_pos=(0.0, -0.10, 0.90),
        target=(0.0, 0.0, 0.04),
        boxes=(),
        observation_ns=t0,
        clock_id="rig_clock",
        salt=12,
    )

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            sc = client.open_scene(
                "continuous_tunneling",
                robot=RobotSpec("pair", effectors={"left": EffectorSpec(), "right": EffectorSpec()}),
            )
            sc.writer.ingest_frames(
                [f0],
                config=cfg,
                plane_hint=PlaneHint.horizontal(0.0),
                robot_state=RobotState(
                    robot_id="pair",
                    timestamp_ns=t0,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(cap_l_init,)),
                        "right": EffectorState(link_capsules_world=(thin_right,)),
                    },
                ),
            )

            # 1. Negative (midpoint tunneling): BOTH default step_m=0.025 AND fine step_m=0.008 return blocked!
            for step_val in (0.025, 0.008):
                q_mid = WholeArmTrajectoryQuery(
                    link_capsule_frames=(
                        ({"p0_xyz_m": [-0.04, -0.012, 0.09], "p1_xyz_m": [0.04, -0.012, 0.09], "radius_m": 0.001},),
                        ({"p0_xyz_m": [-0.04, 0.012, 0.09], "p1_xyz_m": [0.04, 0.012, 0.09], "radius_m": 0.001},),
                    ),
                    step_m=step_val,
                )
                v_mid = sc.queries.check_clearance(q_mid, robot_id="pair", effector_id="left")
                assert v_mid.status == "blocked", (step_val, v_mid)
                assert v_mid.reason == "whole_arm_collision_with_sibling_robot"
                assert v_mid.blocking_entity_id == "robot:pair:right"
                assert v_mid.min_clearance_m is not None and v_mid.min_clearance_m < 0.008

            # 2. Negative (off-center asymmetric tunneling with large step_m=0.10 and small safety_margin_m=0.001)
            sc_asym = client.open_scene(
                "continuous_asymmetric",
                robot=RobotSpec("pair", effectors={"left": EffectorSpec(), "right": EffectorSpec()}),
            )
            sc_asym.writer.ingest_frames(
                [f0],
                config=cfg,
                plane_hint=PlaneHint.horizontal(0.0),
                robot_state=RobotState(
                    robot_id="pair",
                    timestamp_ns=t0,
                    clock_id="rig_clock",
                    effectors={
                        "left": EffectorState(link_capsules_world=(cap_l_init,)),
                        "right": EffectorState(
                            link_capsules_world=(
                                {"p0_xyz_m": [-0.04, 0.017, 0.09], "p1_xyz_m": [0.04, 0.017, 0.09], "radius_m": 0.001},
                            )
                        ),
                    },
                ),
            )
            q_asym = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.04, -0.050, 0.09], "p1_xyz_m": [0.04, -0.050, 0.09], "radius_m": 0.001},),
                    ({"p0_xyz_m": [-0.04, 0.050, 0.09], "p1_xyz_m": [0.04, 0.050, 0.09], "radius_m": 0.001},),
                ),
                step_m=0.10,
                safety_margin_m=0.001,
            )
            v_asym = sc_asym.queries.check_clearance(q_asym, robot_id="pair", effector_id="left")
            assert v_asym.status == "blocked", v_asym
            assert v_asym.reason == "whole_arm_collision_with_sibling_robot"

            # 3. Positive (genuinely clear pass 1 mm above safety_margin_m=0.008 at z=0.101 with default step_m=0.025)
            q_near_clear = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.04, -0.012, 0.101], "p1_xyz_m": [0.04, -0.012, 0.101], "radius_m": 0.001},),
                    ({"p0_xyz_m": [-0.04, 0.012, 0.101], "p1_xyz_m": [0.04, 0.012, 0.101], "radius_m": 0.001},),
                ),
                step_m=0.025,
                safety_margin_m=0.008,
            )
            v_near_clear = sc.queries.check_clearance(q_near_clear, robot_id="pair", effector_id="left")
            assert v_near_clear.status == "clear", v_near_clear

            # 4. Negative fail-closed (unproven near-grazing pass 0.01 mm above safety_margin_m=0.008 at z=0.10001)
            q_graze = WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    ({"p0_xyz_m": [-0.04, -0.012, 0.10001], "p1_xyz_m": [0.04, -0.012, 0.10001], "radius_m": 0.001},),
                    ({"p0_xyz_m": [-0.04, 0.012, 0.10001], "p1_xyz_m": [0.04, 0.012, 0.10001], "radius_m": 0.001},),
                ),
                step_m=0.025,
                safety_margin_m=0.008,
            )
            v_graze = sc.queries.check_clearance(q_graze, robot_id="pair", effector_id="left")
            assert v_graze.status == "unknown", v_graze
            assert v_graze.reason == "whole_arm_continuous_clearance_unproven", v_graze
            assert v_graze.unknown_cause == "unproven_continuous_clearance", v_graze
            assert v_graze.reobservation_hint is not None
    finally:
        service.shutdown()


def test_clearance_continuous_held_obb_vs_measured_voxels_coarse_fine_clear_and_unproven() -> None:
    """Carried held_obb MUST be continuously verified against measured occupied voxels across coarse
    and fine step_m: catches interior voxel collisions at step_m=0.10/0.025/0.008, preserves clear
    without payload or when passing above the obstacle, and fails closed to unknown when near-grazing.
    """
    box = ((-0.005, 0.005, -0.04, 0.04, 0.0, 0.12), (210, 60, 50))
    frames = [
        _render_box_scene_frame(
            cid,
            cam_pos=(0.0, cy, 0.80),
            target=(0.0, 0.0, 0.07),
            boxes=[box],
            fx=340.0,
            fy=340.0,
            observation_ns=10_000_000_000,
            clock_id="rig_clock",
        )[0]
        for cid, cy in (("cam_a", -0.15), ("cam_b", 0.15))
    ]
    payload = OrientedBox3D(
        center_xyz_m=(0.0, 0.0, -0.10),
        extents_xyz_m=(0.005, 0.014, 0.012),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(0.0, 0.0, 1.0),
        up_alignment_cos=1.0,
    )

    def _run_sweep(sc, z_tcp: float, *, held, step_m: float, safety_margin_m: float = 0.008):
        poses = ((-0.045, 0.0, z_tcp), (0.045, 0.0, z_tcp))
        links = tuple((Capsule3D((x, 0.0, z_tcp + 0.03), (x, 0.0, z_tcp), 0.009),) for x, _, _ in poses)
        return sc.queries.check_clearance(
            WholeArmTrajectoryQuery(
                link_capsule_frames=links,
                held_obb=held,
                held_obb_frame="tool",
                effector_poses_world=poses,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_initial_held_volume=False,
            )
        )

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            sc = client.open_scene("continuous_held_obb_voxels")
            sc.writer.ingest_frames(
                frames,
                config=IngestConfig(stride=1, enable_clearance_field=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )

            # 1. Positive control (no held payload): arm links at z in [0.22, 0.25] clear at all step sizes
            for step_val in (0.10, 0.025, 0.008):
                v_no_pay = _run_sweep(sc, 0.22, held=None, step_m=step_val)
                assert v_no_pay.status == "clear", (step_val, v_no_pay)

            # 2. Negative (carried payload hits 10 mm measured obstacle): blocked at coarse 0.10 AND fine 0.025/0.008
            for step_val in (0.10, 0.025, 0.008):
                v_hit = _run_sweep(sc, 0.22, held=payload, step_m=step_val)
                assert v_hit.status == "blocked", (step_val, v_hit)
                assert v_hit.reason == "whole_arm_collision_with_measured_surface", (step_val, v_hit)
                assert v_hit.min_clearance_m is not None and v_hit.min_clearance_m < 0.0

            # 3. Positive (carried payload passes cleanly above obstacle at z_tcp=0.27 -> payload z=0.17)
            for step_val in (0.10, 0.025):
                v_over = _run_sweep(sc, 0.27, held=payload, step_m=step_val)
                assert v_over.status == "clear", (step_val, v_over)

            # 4. Negative fail-closed (near-grazing carried payload within 0.01 mm of safety_margin_m=0.008)
            # Probe exact box-SDF vertical voxel clearance at midpoint x=0 from inside search_r (z_ref=0.242)
            v_mid_ref = sc.queries.check_clearance(
                WholeArmTrajectoryQuery(
                    link_capsule_frames=((Capsule3D((0.0, 0.0, 0.272), (0.0, 0.0, 0.242), 0.009),),),
                    held_obb=payload,
                    held_obb_frame="tool",
                    effector_poses_world=((0.0, 0.0, 0.242),),
                    exclude_initial_held_volume=False,
                )
            )
            assert v_mid_ref.status == "clear" and v_mid_ref.min_clearance_m is not None
            # Shift TCP down so minimum clearance above obstacle top voxels is safety_margin_m + 0.01 mm
            z_graze = 0.242 - (float(v_mid_ref.min_clearance_m) - 0.008) + 1e-5
            v_graze = _run_sweep(sc, z_graze, held=payload, step_m=0.10, safety_margin_m=0.008)
            assert v_graze.status == "unknown", v_graze
            assert v_graze.reason == "whole_arm_continuous_clearance_unproven", v_graze
            assert v_graze.unknown_cause == "unproven_continuous_clearance", v_graze
            assert v_graze.reobservation_hint is not None
    finally:
        service.shutdown()


def test_clearance_continuous_obb_rotation_arc_length_bound_soundness() -> None:
    """SE(3) SLERP rotation MUST use the additive arc-length bound ``trans_len + r * theta`` (not the
    chord ``2 * r * sin(theta/2)``) in both the outer prune and recursive verifier so midpoint arc
    intersections are caught, while clear rotated sweeps remain clear.
    """
    from evidencescene.volumetric.clearance_primitives import _box_sdf_points
    from evidencescene.volumetric.whole_arm_clearance import (
        _obb_motion_arc_length_bound,
        _verify_continuous_obb_interval,
    )

    def _T_rz(theta: float, xyz: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        T = np.eye(4, dtype=np.float64)
        T[0, 0], T[0, 1] = c, -s
        T[1, 0], T[1, 1] = s, c
        T[:3, 3] = np.asarray(xyz, dtype=np.float64)
        return T

    # 1. Exact helper-level counterexample from rereview: Rz(-0.059) -> Rz(+0.059), lever r=0.5 m
    T0 = _T_rz(-0.059)
    T1 = _T_rz(+0.059)
    held_c = np.array([0.5, 0.0, 0.0], dtype=np.float64)
    held_R = np.eye(3, dtype=np.float64)
    half_ext = np.array([1e-6, 1e-6, 1e-6], dtype=np.float64)
    bound_r = float(np.linalg.norm(held_c) + np.linalg.norm(half_ext))
    margin = 4e-6

    L_full, trans_len, ang_total = _obb_motion_arc_length_bound(T0, T1, bound_r)
    assert trans_len == 0.0
    assert math.isclose(ang_total, 0.118, abs_tol=1e-12)
    # Arc length strictly dominates chord 2*r*sin(theta/2)
    L_chord = 2.0 * bound_r * math.sin(0.5 * ang_total)
    assert L_full > L_chord

    pt_mid = np.array([[0.5, 0.0, 0.0]], dtype=np.float64)

    def _eval_pt(pt: np.ndarray):
        def _fn(cw: np.ndarray, rw: np.ndarray) -> tuple[float, np.ndarray]:
            return float(_box_sdf_points(pt, cw, rw, half_ext)[0]), pt[0]
        return _fn

    eval_hit = _eval_pt(pt_mid)
    d0_hit, _ = eval_hit(T0[:3, :3] @ held_c, T0[:3, :3] @ held_R)
    d1_hit, _ = eval_hit(T1[:3, :3] @ held_c, T1[:3, :3] @ held_R)
    assert d0_hit > 0.029 and d1_hit > 0.029
    # Confirm chord bound would falsely prune (>= margin) while arc-length bound triggers refinement (< margin)
    assert 0.5 * (d0_hit + d1_hit - L_chord) >= margin
    assert 0.5 * (d0_hit + d1_hit - L_full) < margin
    st_hit, min_c_hit, hit_u, _, evals_hit = _verify_continuous_obb_interval(
        T0, T1, held_c, held_R, bound_r, d0_hit, d1_hit, eval_hit, margin
    )
    assert st_hit == "blocked", (st_hit, min_c_hit, hit_u, evals_hit)
    assert min_c_hit <= 1e-12 and hit_u is not None and math.isclose(hit_u, 0.5, abs_tol=1e-9)
    assert evals_hit >= 1

    # Positive control (far outside arc): proven clear in 0 bisection evals
    pt_far = np.array([[0.55, 0.0, 0.0]], dtype=np.float64)
    eval_far = _eval_pt(pt_far)
    d0_far, _ = eval_far(T0[:3, :3] @ held_c, T0[:3, :3] @ held_R)
    d1_far, _ = eval_far(T1[:3, :3] @ held_c, T1[:3, :3] @ held_R)
    st_far, _, _, _, evals_far = _verify_continuous_obb_interval(
        T0, T1, held_c, held_R, bound_r, d0_far, d1_far, eval_far, margin
    )
    assert st_far == "clear" and evals_far == 0

    # Positive control (0.5 mm outside arc vs 0.2 mm margin): triggers bisection and mathematically proves clear
    pt_near = np.array([[0.5005, 0.0, 0.0]], dtype=np.float64)
    eval_near = _eval_pt(pt_near)
    d0_near, _ = eval_near(T0[:3, :3] @ held_c, T0[:3, :3] @ held_R)
    d1_near, _ = eval_near(T1[:3, :3] @ held_c, T1[:3, :3] @ held_R)
    st_near, min_c_near, _, _, evals_near = _verify_continuous_obb_interval(
        T0, T1, held_c, held_R, bound_r, d0_near, d1_near, eval_near, 2e-4
    )
    assert st_near == "clear" and min_c_near > 0.0004 and evals_near >= 1

    # 2. Public SceneClient end-to-end rotating held_obb vs measured voxel obstacle regression
    # Obstacle at (0.25, 0.0, 0..0.12), narrow in Y (+/- 4 mm); TCP rotates in place at (-0.25, 0, z_tcp)
    # carrying an offset held_obb at (0.50, 0, -0.10) across Rz(-0.059) -> Rz(+0.059):
    # - Endpoints sit at y = +/- 29.5 mm (strictly clear of obstacle by ~18 mm > safety_margin_m=8 mm)
    # - Discrete slices stay endpoints-only (pose_slice_count == 2)
    # - Continuous verifier catches the midpoint arc penetration at (0.25, 0.0, 0.10) with min_clearance_m < 0
    obs_box = ((0.244, 0.256, -0.004, 0.004, 0.0, 0.12), (210, 60, 50))
    frames = [
        _render_box_scene_frame(
            cid,
            cam_pos=(0.25, cy, 0.80),
            target=(0.25, 0.0, 0.07),
            boxes=[obs_box],
            fx=340.0,
            fy=340.0,
            observation_ns=10_000_000_000,
            clock_id="rig_clock",
        )[0]
        for cid, cy in (("cam_a", -0.15), ("cam_b", 0.15))
    ]
    rot_payload = OrientedBox3D(
        center_xyz_m=(0.50, 0.0, -0.10),
        extents_xyz_m=(0.012, 0.006, 0.012),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(0.0, 0.0, 1.0),
        up_alignment_cos=1.0,
    )
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            sc = client.open_scene("continuous_obb_rotation_arc")
            sc.writer.ingest_frames(
                frames,
                config=IngestConfig(stride=1, enable_clearance_field=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )

            def _run_rot(z_tcp: float, held):
                t_a = _T_rz(-0.059, (-0.25, 0.0, z_tcp))
                t_b = _T_rz(+0.059, (-0.25, 0.0, z_tcp))
                # Keep link capsule directly above scene center at x=0.25 (visible in camera FOV, well above box)
                cap_a = Capsule3D((0.25, -0.015, z_tcp + 0.03), (0.25, -0.015, z_tcp), 0.009)
                cap_b = Capsule3D((0.25, +0.015, z_tcp + 0.03), (0.25, +0.015, z_tcp), 0.009)
                return sc.queries.check_clearance(
                    WholeArmTrajectoryQuery(
                        link_capsule_frames=((cap_a,), (cap_b,)),
                        held_obb=held,
                        held_obb_frame="tool",
                        effector_poses_world=(t_a.tolist(), t_b.tolist()),
                        step_m=0.10,
                        exclude_initial_held_volume=False,
                    )
                )

            v_rot_hit = _run_rot(0.20, rot_payload)
            assert v_rot_hit.status == "blocked", v_rot_hit
            assert v_rot_hit.reason == "whole_arm_collision_with_measured_surface", v_rot_hit
            assert v_rot_hit.metrics["pose_slice_count"] == 2, v_rot_hit.metrics
            assert int(v_rot_hit.metrics["continuous_bisection_evals"]) >= 3, v_rot_hit.metrics
            assert v_rot_hit.min_clearance_m is not None and v_rot_hit.min_clearance_m < 0.0

            v_rot_no_pay = _run_rot(0.20, None)
            assert v_rot_no_pay.status == "clear", v_rot_no_pay

            v_rot_over = _run_rot(0.27, rot_payload)
            assert v_rot_over.status == "clear", v_rot_over
            assert v_rot_over.metrics["pose_slice_count"] == 2, v_rot_over.metrics
    finally:
        service.shutdown()


def test_clearance_small_rotation_preserves_endpoints_and_interpolates_stably() -> None:
    """Small SO(3) rotations (including ``ang <= 1e-5`` and ``ang <= 1e-9`` rad) MUST preserve exact
    start/end orientations and interpolate interior poses stably across both forward and reversed
    trajectories, never repeating ``R0`` at ``alpha == 1.0`` or dropping distinct terminal keyframes.
    """
    from scipy.spatial.transform import Rotation

    from evidencescene.volumetric.clearance_primitives import (
        _interpolate_se3_segment,
        _interpolate_so3_at_alphas,
        _so3_relative_angle_and_axis,
    )
    from evidencescene.volumetric.whole_arm_clearance import _interpolate_se3_at_alphas

    # 1. Direct SO(3)/SE(3) interpolation precision & exact endpoint preservation
    base_R = Rotation.from_euler("xyz", [0.4, -0.3, 0.9]).as_matrix()
    alphas = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    for delta_rad in (8e-6, 1e-11, math.pi - 1e-6, math.pi):
        R0 = base_R.copy()
        R1 = base_R @ Rotation.from_rotvec(np.array([0.0, delta_rad, 0.0], dtype=np.float64)).as_matrix()
        ang_est, _ = _so3_relative_angle_and_axis(R0, R1)
        assert math.isclose(ang_est, delta_rad, rel_tol=1e-4, abs_tol=1e-13), (delta_rad, ang_est)

        rots_fwd, ang_fwd = _interpolate_so3_at_alphas(R0, R1, alphas)
        rots_rev, ang_rev = _interpolate_so3_at_alphas(R1, R0, alphas)
        assert math.isclose(ang_fwd, delta_rad, rel_tol=1e-4, abs_tol=1e-13)
        assert math.isclose(ang_rev, delta_rad, rel_tol=1e-4, abs_tol=1e-13)
        assert np.array_equal(rots_fwd[0], R0)
        assert np.array_equal(rots_fwd[-1], R1)
        assert np.array_equal(rots_rev[0], R1)
        assert np.array_equal(rots_rev[-1], R0)

        for idx, a in enumerate(alphas):
            R_a = rots_fwd[idx]
            assert np.allclose(R_a.T @ R_a, np.eye(3), atol=1e-12)
            assert math.isclose(float(np.linalg.det(R_a)), 1.0, abs_tol=1e-12)
            if delta_rad < math.pi - 1e-3:
                R_exp = base_R @ Rotation.from_rotvec(np.array([0.0, float(a) * delta_rad, 0.0])).as_matrix()
                assert np.allclose(R_a, R_exp, atol=1e-13), (delta_rad, a, np.max(np.abs(R_a - R_exp)))
                assert np.allclose(rots_rev[len(alphas) - 1 - idx], R_exp, atol=1e-13)
            else:
                a0, _ = _so3_relative_angle_and_axis(R0, R_a)
                a1, _ = _so3_relative_angle_and_axis(R_a, R1)
                assert math.isclose(a0, float(a) * delta_rad, abs_tol=1e-5)
                assert math.isclose(a1, (1.0 - float(a)) * delta_rad, abs_tol=1e-5)

    # Verify both SE(3) interpolation helpers preserve small-rotation endpoints and interior poses
    T0_s = np.eye(4, dtype=np.float64)
    T0_s[:3, :3] = base_R
    T0_s[:3, 3] = np.array([-0.25, 0.0, 0.24], dtype=np.float64)
    T1_s = np.eye(4, dtype=np.float64)
    T1_s[:3, :3] = base_R @ Rotation.from_rotvec(np.array([0.0, 8e-6, 0.0], dtype=np.float64)).as_matrix()
    T1_s[:3, 3] = np.array([-0.20, 0.0, 0.24], dtype=np.float64)

    rots_w, trans_w, _, _ = _interpolate_se3_at_alphas(T0_s, T1_s, np.array([0.0, 0.5, 1.0], dtype=np.float64))
    assert np.array_equal(rots_w[0], T0_s[:3, :3]) and np.array_equal(rots_w[-1], T1_s[:3, :3])
    assert np.array_equal(trans_w[0], T0_s[:3, 3]) and np.array_equal(trans_w[-1], T1_s[:3, 3])
    R_mid_exp = base_R @ Rotation.from_rotvec(np.array([0.0, 4e-6, 0.0], dtype=np.float64)).as_matrix()
    assert np.allclose(rots_w[1], R_mid_exp, atol=1e-14)

    rots_seg, trans_seg, ts_seg, _ = _interpolate_se3_segment(T0_s, T1_s, step_m=0.025)
    assert len(ts_seg) == 3
    assert np.array_equal(rots_seg[0], T0_s[:3, :3]) and np.array_equal(rots_seg[-1], T1_s[:3, :3])
    assert np.array_equal(trans_seg[0], T0_s[:3, 3]) and np.array_equal(trans_seg[-1], T1_s[:3, 3])
    assert np.allclose(rots_seg[1], R_mid_exp, atol=1e-14)

    # 2. Public SceneClient end-to-end counterexample: Ry(0) clear, Ry(8e-6) blocked
    obs_box = ((0.244, 0.256, -0.004, 0.004, 0.0, 0.12), (210, 60, 50))
    frames = [
        _render_box_scene_frame(
            cid,
            cam_pos=(0.25, cy, 0.80),
            target=(0.25, 0.0, 0.07),
            boxes=[obs_box],
            fx=340.0,
            fy=340.0,
            observation_ns=10_000_000_000,
            clock_id="rig_clock",
        )[0]
        for cid, cy in (("cam_a", -0.15), ("cam_b", 0.15))
    ]
    held = OrientedBox3D(
        center_xyz_m=(0.50, 0.0, -0.10),
        extents_xyz_m=(0.012, 0.006, 0.012),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(0.0, 0.0, 1.0),
        up_alignment_cos=1.0,
    )
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            sc = client.open_scene("small_rotation_endpoint_preservation")
            sc.writer.ingest_frames(
                frames,
                config=IngestConfig(stride=1, enable_clearance_field=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )

            def _eval_angles(z_tcp: float, angles_rad: Sequence[float], step_m: float = 0.10):
                poses = []
                for ang_y in angles_rad:
                    T = np.eye(4, dtype=np.float64)
                    T[:3, 3] = np.array([-0.25, 0.0, z_tcp], dtype=np.float64)
                    T[:3, :3] = Rotation.from_rotvec(np.array([0.0, float(ang_y), 0.0], dtype=np.float64)).as_matrix()
                    poses.append(T.tolist())
                cap = Capsule3D((0.25, 0.0, z_tcp + 0.03), (0.25, 0.0, z_tcp), 0.009)
                return sc.queries.check_clearance(
                    WholeArmTrajectoryQuery(
                        link_capsule_frames=tuple((cap,) for _ in angles_rad),
                        held_obb=held,
                        held_obb_frame="tool",
                        effector_poses_world=tuple(poses),
                        step_m=step_m,
                        exclude_initial_held_volume=False,
                    )
                )

            # Bisect exact clear/blocked threshold at Ry(0) under default 8 mm margin
            lo_z, hi_z = 0.20, 0.27
            for _ in range(44):
                mid_z = 0.5 * (lo_z + hi_z)
                if _eval_angles(mid_z, (0.0,)).status == "blocked":
                    lo_z = mid_z
                else:
                    hi_z = mid_z

            # (a) Repro regime: Ry(0) clear, Ry(8e-6) blocked -> BOTH forward and reversed MUST be blocked
            z_edge = hi_z + 2e-6
            v_start = _eval_angles(z_edge, (0.0,))
            v_end = _eval_angles(z_edge, (8e-6,))
            v_fwd = _eval_angles(z_edge, (0.0, 8e-6))
            v_rev = _eval_angles(z_edge, (8e-6, 0.0))
            assert v_start.status == "clear", v_start
            assert v_end.status == "blocked", v_end
            assert v_fwd.status == "blocked", v_fwd
            assert v_fwd.reason == "whole_arm_collision_with_measured_surface", v_fwd
            assert v_fwd.metrics["pose_slice_count"] == 2, v_fwd.metrics
            assert v_rev.status == "blocked", v_rev
            assert v_rev.reason == "whole_arm_collision_with_measured_surface", v_rev
            assert v_rev.metrics["pose_slice_count"] == 2, v_rev.metrics

            # (b) Ultra-tiny rotation (1e-9 rad): neither acos cancellation nor eff_disp<=1e-9 may drop T1
            z_tiny = hi_z + 2e-10
            assert _eval_angles(z_tiny, (0.0,)).status == "clear"
            assert _eval_angles(z_tiny, (1e-9,)).status == "blocked"
            v_tiny_fwd = _eval_angles(z_tiny, (0.0, 1e-9))
            v_tiny_rev = _eval_angles(z_tiny, (1e-9, 0.0))
            assert v_tiny_fwd.status == "blocked" and v_tiny_fwd.metrics["pose_slice_count"] == 2, v_tiny_fwd
            assert v_tiny_rev.status == "blocked" and v_tiny_rev.metrics["pose_slice_count"] == 2, v_tiny_rev

            # (c) Safe controls above threshold: both forward and reversed small rotations are clear
            z_safe = hi_z + 5e-4
            v_safe_fwd = _eval_angles(z_safe, (0.0, 8e-6))
            v_safe_rev = _eval_angles(z_safe, (8e-6, 0.0))
            assert v_safe_fwd.status == "clear", v_safe_fwd
            assert v_safe_rev.status == "clear", v_safe_rev
    finally:
        service.shutdown()


def test_clearance_robot_self_occlusion_vs_external_foreground_occlusion() -> None:
    """Swept & whole-arm clearance MUST partition robot link self-occlusion from external foreground
    occlusion while preserving fail-closed ``status='unknown'``, exposing ``self_occluded_ratio`` and
    ``external_foreground_occluded_ratio``, and emitting fixed-camera link-repositioning hints.
    """
    from evidencescene.volumetric.clearance_primitives import _classify_unobserved_probes_cause
    from evidencescene.volumetric.graph_types import CalibratedViewAdapter

    cam_pos = (0.0, -0.55, 0.36)
    cam_target = (0.0, 0.0, 0.14)
    # Robot forearm link positioned along the camera ray from cam_pos to swept corridor (x in [-0.05, 0.05], y=0.05, z=0.12)
    arm_box = ((-0.12, 0.12, -0.185, -0.135, 0.179, 0.229), (120, 125, 130))
    arm_cap = Capsule3D((-0.12, -0.16, 0.204), (0.12, -0.16, 0.204), 0.032)
    # External foreground wall sitting IN FRONT of the robot arm along the same camera rays
    ext_wall_box = ((-0.16, 0.16, -0.36, -0.32, 0.22, 0.33), (180, 90, 70))
    # Side-by-side external obstacle (10 cm clear of arm_cap end at x=0.12) for mixed partition verification
    ext_side_box = ((0.22, 0.30, -0.185, -0.135, 0.179, 0.229), (190, 80, 60))

    f_arm, wpts_arm = _render_box_scene_frame(
        "cam_fixed",
        cam_pos=cam_pos,
        target=cam_target,
        boxes=[arm_box],
        width=160,
        height=120,
        fx=320.0,
        fy=320.0,
        observation_ns=10_000_000_000,
        clock_id="rig_clock",
    )
    # Masked variant where robot pixels are stripped via exclude_mask AND zeroed in depth_m
    arm_mask = np.isfinite(wpts_arm[..., 2]) & (wpts_arm[..., 2] > 0.10)
    assert int(np.count_nonzero(arm_mask)) > 20
    depth_masked_zero = np.array(f_arm.depth_m, dtype=np.float32, copy=True)
    depth_masked_zero[arm_mask] = 0.0
    f_arm_masked = CalibratedRGBDFrame(
        camera_id="cam_fixed",
        rgb_u8=f_arm.rgb_u8,
        depth_m=depth_masked_zero,
        intrinsics_3x3=f_arm.intrinsics_3x3,
        world_from_camera_4x4=f_arm.world_from_camera_4x4,
        observation_ns=10_000_000_000,
        sensor_clock_id="rig_clock",
        exclude_mask=arm_mask,
        mount="fixed_world",
        min_depth_m=0.05,
        max_depth_m=3.0,
    )
    f_arm_wrist = CalibratedRGBDFrame(
        camera_id="wrist_cam",
        rgb_u8=f_arm.rgb_u8,
        depth_m=f_arm.depth_m,
        intrinsics_3x3=f_arm.intrinsics_3x3,
        world_from_camera_4x4=f_arm.world_from_camera_4x4,
        observation_ns=10_000_000_000,
        sensor_clock_id="rig_clock",
        mount="wrist",
        min_depth_m=0.05,
        max_depth_m=3.0,
    )
    f_wall_front, _ = _render_box_scene_frame(
        "cam_fixed",
        cam_pos=cam_pos,
        target=cam_target,
        boxes=[arm_box, ext_wall_box],
        width=160,
        height=120,
        fx=320.0,
        fy=320.0,
        observation_ns=10_000_000_000,
        clock_id="rig_clock",
    )
    # Unoccluding posture: robot arm moved high above the camera line of sight (fresh SceneCursor)
    arm_cap_clear = Capsule3D((-0.12, -0.16, 0.44), (0.12, -0.16, 0.44), 0.032)
    f_recovered, _ = _render_box_scene_frame(
        "cam_fixed",
        cam_pos=cam_pos,
        target=cam_target,
        boxes=[],
        width=160,
        height=120,
        fx=320.0,
        fy=320.0,
        observation_ns=11_000_000_000,
        clock_id="rig_clock",
    )

    def _pose(xyz: tuple[float, float, float]) -> list[list[float]]:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = np.asarray(xyz, dtype=np.float64)
        return T.tolist()

    sw_query = SweptPathQuery(
        waypoints=(_pose((-0.05, 0.05, 0.12)), _pose((0.05, 0.05, 0.12))),
        tool_capsule=Capsule3D((0.0, 0.0, -0.015), (0.0, 0.0, 0.015), 0.012),
        held_obb=None,
        step_m=0.02,
    )
    wa_query = WholeArmTrajectoryQuery(
        link_capsule_frames=(
            (Capsule3D((-0.05, 0.05, 0.105), (-0.05, 0.05, 0.135), 0.012),),
            (Capsule3D((0.05, 0.05, 0.105), (0.05, 0.05, 0.135), 0.012),),
        ),
        held_obb=None,
        step_m=0.02,
    )
    robot_synced = RobotState(
        robot_id="default",
        link_capsules_world=(arm_cap,),
        timestamp_ns=10_000_000_000,
        clock_id="rig_clock",
    )

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            # 1. Fixed camera + robot link shadow (raw depth) -> unknown(robot_self_occlusion) + link-reposition hint
            sc_self = client.open_scene("self_occ_fixed_raw")
            sc_self.writer.ingest_frames(
                [f_arm],
                config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=True),
                robot_state=robot_synced,
                plane_hint=PlaneHint.horizontal(0.0),
            )
            for q_label, q_obj in (("swept", sw_query), ("whole_arm", wa_query)):
                v = sc_self.queries.check_clearance(q_obj)
                assert v.status == "unknown", (q_label, v)
                assert v.unknown_cause == "robot_self_occlusion", (q_label, v)
                assert v.camera_repositioning_supported is False, (q_label, v)
                assert float(v.metrics["self_occluded_ratio"]) > 0.5, (q_label, v.metrics)
                assert float(v.metrics["external_foreground_occluded_ratio"]) == 0.0, (q_label, v.metrics)
                assert (
                    float(v.observed_free_ratio or 0.0)
                    + float(v.metrics["self_occluded_ratio"])
                    + float(v.metrics["external_foreground_occluded_ratio"])
                ) <= 1.0 + 1e-5
                assert v.reobservation_hint is not None, (q_label, v)
                assert v.reobservation_hint["unknown_cause"] == "robot_self_occlusion"
                assert v.reobservation_hint["camera_repositioning_supported"] is False
                assert v.reobservation_hint["recommended_camera_role"] is None
                assert v.reobservation_hint["recommended_viewpoint_xyz_m"] is None
                assert v.reobservation_hint["recovery_action"] == "reposition_occluding_robot_links_and_reingest"
                assert "SceneCursor" in v.reobservation_hint["reason"]

            # 1b. Recovery: move occluding link out of camera line of sight + re-ingest fresh SceneCursor -> clear
            sc_self.writer.ingest_frames(
                [f_recovered],
                config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=True),
                robot_state=RobotState(
                    robot_id="default",
                    link_capsules_world=(arm_cap_clear,),
                    timestamp_ns=11_000_000_000,
                    clock_id="rig_clock",
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            for q_label, q_obj in (("swept", sw_query), ("whole_arm", wa_query)):
                v_rec = sc_self.queries.check_clearance(q_obj)
                assert v_rec.status == "clear", (q_label, v_rec)
                assert v_rec.unknown_cause is None
                assert float(v_rec.metrics["self_occluded_ratio"]) == 0.0
                assert float(v_rec.metrics["external_foreground_occluded_ratio"]) == 0.0

            # 2. Fixed camera + 2D exclude_mask with zeroed depth -> ray-vs-capsule still classifies robot_self_occlusion
            sc_mask = client.open_scene("self_occ_fixed_masked")
            sc_mask.writer.ingest_frames(
                [f_arm_masked],
                config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=True),
                robot_state=robot_synced,
                plane_hint=PlaneHint.horizontal(0.0),
            )
            for q_label, q_obj in (("swept", sw_query), ("whole_arm", wa_query)):
                v_m = sc_mask.queries.check_clearance(q_obj)
                assert v_m.status == "unknown", (q_label, v_m)
                assert v_m.unknown_cause == "robot_self_occlusion", (q_label, v_m)
                assert float(v_m.metrics["self_occluded_ratio"]) > 0.5, (q_label, v_m.metrics)
                assert float(v_m.metrics["external_foreground_occluded_ratio"]) == 0.0, (q_label, v_m.metrics)
                assert v_m.reobservation_hint is not None
                assert v_m.reobservation_hint["recovery_action"] == "reposition_occluding_robot_links_and_reingest"

            # 3. External wall IN FRONT of robot arm -> MUST classify external foreground_occlusion (NOT self-occlusion!)
            sc_wall = client.open_scene("ext_wall_in_front_of_arm")
            sc_wall.writer.ingest_frames(
                [f_wall_front],
                config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=True),
                robot_state=robot_synced,
                plane_hint=PlaneHint.horizontal(0.0),
            )
            for q_label, q_obj in (("swept", sw_query), ("whole_arm", wa_query)):
                v_w = sc_wall.queries.check_clearance(q_obj)
                assert v_w.status == "unknown", (q_label, v_w)
                assert v_w.unknown_cause == "foreground_occlusion", (q_label, v_w)
                assert float(v_w.metrics["self_occluded_ratio"]) == 0.0, (q_label, v_w.metrics)
                assert float(v_w.metrics["external_foreground_occluded_ratio"]) > 0.5, (q_label, v_w.metrics)
                assert v_w.reobservation_hint is not None
                assert v_w.reobservation_hint["unknown_cause"] == "foreground_occlusion"
                assert v_w.reobservation_hint["recovery_action"] == "reobservation_unavailable_fixed_cameras"

            # 4. Movable wrist camera + robot self-occlusion -> camera_repositioning_supported=True + wrist hint
            sc_wrist = client.open_scene("self_occ_wrist_cam")
            sc_wrist.writer.ingest_frames(
                [f_arm_wrist],
                config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=True),
                robot_state=robot_synced,
                plane_hint=PlaneHint.horizontal(0.0),
            )
            v_wr = sc_wrist.queries.check_clearance(sw_query)
            assert v_wr.status == "unknown", v_wr
            assert v_wr.unknown_cause == "robot_self_occlusion", v_wr
            assert v_wr.camera_repositioning_supported is True
            assert v_wr.reobservation_hint is not None
            assert v_wr.reobservation_hint["recommended_camera_role"] == "wrist"
            assert v_wr.reobservation_hint["recommended_viewpoint_xyz_m"] is not None
            assert v_wr.reobservation_hint["recovery_action"] == "reposition_camera_or_occluding_robot_links"
    finally:
        service.shutdown()

    # 5. Direct mixed partition + conservative tie-breaking check on _classify_unobserved_probes_cause
    f_mixed, _ = _render_box_scene_frame(
        "cam_fixed",
        cam_pos=cam_pos,
        target=cam_target,
        boxes=[arm_box, ext_side_box],
        width=320,
        height=160,
        fx=180.0,
        fy=180.0,
        observation_ns=10_000_000_000,
        clock_id="rig_clock",
    )
    view_mix = CalibratedViewAdapter(
        camera_id="cam_fixed",
        rgb_u8=f_mixed.rgb_u8,
        depth_m=f_mixed.depth_m,
        intrinsics_3x3=f_mixed.intrinsics_3x3,
        world_from_camera_4x4=f_mixed.world_from_camera_4x4,
        camera_role="fixed",
    )
    # 3 probes behind robot arm (x in [-0.04, 0.0, 0.04]) and 2 probes behind ext_side_box (x in [0.38, 0.42])
    self_pts = np.array([[-0.04, 0.05, 0.12], [0.0, 0.05, 0.12], [0.04, 0.05, 0.12]], dtype=np.float64)
    ext_pts = np.array([[0.38, 0.05, 0.12], [0.42, 0.05, 0.12]], dtype=np.float64)

    c_self_dom, cnt_self_dom = _classify_unobserved_probes_cause(
        np.vstack([self_pts, ext_pts]),
        [view_mix],
        robot_capsules=(arm_cap,),
    )
    assert c_self_dom == "robot_self_occlusion", (c_self_dom, cnt_self_dom)
    assert cnt_self_dom["robot_self_occlusion"] == 3 and cnt_self_dom["foreground_occlusion"] == 2

    # Exact 2-vs-2 tie fails conservatively to external foreground_occlusion
    c_tie, cnt_tie = _classify_unobserved_probes_cause(
        np.vstack([self_pts[:2], ext_pts]),
        [view_mix],
        robot_capsules=(arm_cap,),
    )
    assert c_tie == "foreground_occlusion", (c_tie, cnt_tie)
    assert cnt_tie["robot_self_occlusion"] == 2 and cnt_tie["foreground_occlusion"] == 2

    # External dominant (1 self vs 2 external) -> foreground_occlusion
    c_ext_dom, cnt_ext_dom = _classify_unobserved_probes_cause(
        np.vstack([self_pts[:1], ext_pts]),
        [view_mix],
        robot_capsules=(arm_cap,),
    )
    assert c_ext_dom == "foreground_occlusion", (c_ext_dom, cnt_ext_dom)
    assert cnt_ext_dom["robot_self_occlusion"] == 1 and cnt_ext_dom["foreground_occlusion"] == 2
