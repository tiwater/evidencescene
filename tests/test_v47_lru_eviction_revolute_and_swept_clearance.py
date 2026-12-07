"""EvidenceScene v4.7 test suite: es-c7c (P0), es-ojb (P1), and es-7vr (P1).

Verifies over both ``SceneClient.in_process`` and live ``SceneHTTPServer`` (POSIX SHM & binary wire):
1. [P0 / es-c7c] Deterministic LRU eviction for unbound auto-entities (``obj_*`` / ``res_*``) across
   long mobile multi-station episodes (400+ sequential transient clusters):
   - Zero ``SceneCapacityError`` across 90+ station ingests (>400 transient clusters vs ``max_entities=256``);
   - Strictly protects user-bound, held (``held_by_effector``), fixture-linked, and active in-FOV entities;
   - Exposes ``evicted_auto_entity_count`` in ingest telemetry while keeping ``SceneStore`` fail-closed
     if >``max_entities`` protected user-named entities are committed directly.
2. [P1 / es-ojb] Viewpoint-invariant ``assess_revolute_articulation``:
   - Baseline static voxel subtraction + outward-hemisphere guard prevents false-positive ``open`` (>85 deg)
     on untouched closed doors next to prominent static cabinet side walls;
   - Opening angle drifts < 5 deg across large lateral base/camera translations for both closed & open doors,
     while masking ``robot_link_capsules_world``;
   - Radial continuity rejects disconnected side wall patches, and genuinely ambiguous bimodal panels fail
     closed with ``decision="unknown"`` and ``reobservation_hint``.
3. [P1 / es-7vr] ``check_swept_clearance`` held-OBB spatial cluster exclusion & merged-region free-space fusion:
   - Spatially excludes re-clustered auto-entities (``obj_*``) overlapping the rigidly transformed ``held_obb``
     at ``waypoints[0]`` regardless of ID churn after ``move_base`` / wrist motion, while still blocking on
     real external obstacles;
   - ``use_merged_region_memory=True`` uses persisted calibrated views from ``merge_region_observation`` to
     certify free space inside transiently shadowed recessed cavities (``fabricated_depth=False``), while
     remaining strictly fail-closed (``blocked``) on any measured interior obstacle.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import Capsule3D, OrientedBox3D, PlaneHint
from evidencescene.spatial_state import EntityLifecycleRecord, SceneCapacityError, SceneStore


def _look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_boxes_and_rot_boxes(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    rot_boxes: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, tuple[int, int, int], str]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 240.0,
    fy: float = 240.0,
    plane_z: float | None = 0.0,
    mount: str = "head",
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer supporting AABBs and yaw-rotated OBBs."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    if plane_z is not None:
        dz = dirs_w[:, 2]
        t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    else:
        t_best = np.full(len(dirs_w), np.inf, dtype=np.float64)
    rgb = np.full((len(dirs_w), 3), (176, 178, 182), dtype=np.uint8)
    tag_ids = np.full(len(dirs_w), -1, dtype=np.int32)
    tag_names: list[str] = []
    tag_to_id: dict[str, int] = {}

    def _tid(tag: str) -> int:
        if tag not in tag_to_id:
            tag_to_id[tag] = len(tag_names)
            tag_names.append(tag)
        return tag_to_id[tag]

    for (x0, x1, y0, y1, z0, z1), col, tag in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best) & (tmin <= max_depth_m)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    for (bcx, bcy), (hx, hy), (z0, z1), yaw_rad, col, tag in rot_boxes:
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        rel_o = ori - np.array([bcx, bcy, 0.0], dtype=np.float64)
        ori_l = np.array([ca * rel_o[0] + sa * rel_o[1], -sa * rel_o[0] + ca * rel_o[1], rel_o[2]], dtype=np.float64)
        dirs_l = np.column_stack(
            [
                ca * dirs_w[:, 0] + sa * dirs_w[:, 1],
                -sa * dirs_w[:, 0] + ca * dirs_w[:, 1],
                dirs_w[:, 2],
            ]
        )
        inv_dl = np.where(np.abs(dirs_l) > 1e-9, 1.0 / np.where(np.abs(dirs_l) > 1e-9, dirs_l, 1.0), np.inf)
        bmin_l = np.array([-hx, -hy, z0], dtype=np.float64)
        bmax_l = np.array([hx, hy, z1], dtype=np.float64)
        t1 = (bmin_l - ori_l) * inv_dl
        t2 = (bmax_l - ori_l) * inv_dl
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best) & (tmin <= max_depth_m)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= max_depth_m), t_best, 0.0).reshape(height, width).astype(np.float32)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=0.03,
        max_depth_m=max_depth_m,
        mount=mount,
        observation_ns=observation_ns,
    )
    return frame, masks


def _door_rot_box(
    hinge_xy: tuple[float, float],
    length_m: float,
    thickness_m: float,
    z_range: tuple[float, float],
    angle_rad: float,
    rgb: tuple[int, int, int],
    tag: str,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, tuple[int, int, int], str]:
    """Create a yaw-rotated door panel box radiating from ``hinge_xy`` along ``angle_rad``."""
    cx = hinge_xy[0] + 0.5 * length_m * math.cos(angle_rad)
    cy = hinge_xy[1] + 0.5 * length_m * math.sin(angle_rad)
    return ((cx, cy), (0.5 * length_m, 0.5 * thickness_m), z_range, angle_rad, rgb, tag)


def _pose_at(xyz: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def test_v47_es_c7c_lru_eviction_400_transient_clusters_protects_bound_held_and_active() -> None:
    """es-c7c (P0): 400+ transient auto-clusters across mobile stations never raise SceneCapacityError & protect bound/held/active."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        scene = client.open_scene("v47_c7c_mobile_400")
        # Station 0: register user-bound entity `bowl` + held entity `held_mug`
        bowl_box = ((0.16, 0.24, -0.04, 0.04, 0.0, 0.06), (220, 75, 55), "bowl")
        f0, m0 = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=(0.20, -0.35, 0.52),
            target=(0.20, 0.0, 0.03),
            boxes=[bowl_box],
            width=120,
            height=90,
            fx=140.0,
            fy=140.0,
            observation_ns=1_000_000,
        )
        scene.writer.ingest_frames(
            [f0],
            plane_hint=PlaneHint.horizontal(0.0),
            stride=2,
            enable_entity_graph=True,
            enable_tracking=True,
            enable_clearance_field=False,
        )
        ys_b, xs_b = np.nonzero(m0["bowl"])
        scene.writer.bind_entity("bowl", camera_id="head", pixel_uv=(int(np.median(xs_b)), int(np.median(ys_b))))
        scene.writer.publish_entity_lifecycle(
            "held_mug",
            (0.20, -0.15, 0.30),
            state="held_by_effector",
            effector_id="right_arm",
            reason="grasped_at_station_0",
        )

        # Drive across 85 mobile stations, 5 distinct transient cubes per station -> 425+ unique transient `obj_*` clusters!
        total_evicted = 0
        last_station_visible_ids: set[str] = set()
        for st_idx in range(1, 86):
            sx = 1.2 * float(st_idx)
            station_boxes = [
                ((sx + dx - 0.025, sx + dx + 0.025, dy - 0.025, dy + 0.025, 0.0, 0.055), (60 + 30 * k, 150, 200 - 20 * k), f"c{k}")
                for k, (dx, dy) in enumerate([(-0.14, -0.08), (0.0, -0.08), (0.14, -0.08), (-0.07, 0.08), (0.09, 0.08)])
            ]
            f_st, _ = _render_boxes_and_rot_boxes(
                "head",
                cam_pos=(sx, -0.40, 0.55),
                target=(sx, 0.0, 0.02),
                boxes=station_boxes,
                width=120,
                height=90,
                fx=140.0,
                fy=140.0,
                observation_ns=(st_idx + 1) * 1_000_000,
            )
            res = scene.writer.ingest_frames(
                [f_st],
                plane_hint=PlaneHint.horizontal(0.0),
                stride=2,
                entity_graph_min_points=8,
                enable_entity_graph=True,
                enable_tracking=True,
                enable_clearance_field=False,
                station_xyyaw=(sx, -0.40, 0.0),
            )
            ev_cnt = int(res.get("evicted_auto_entity_count", 0))
            total_evicted += ev_cnt
            assert ev_cnt == int(res["volumetric_graph"]["evicted_auto_entity_count"])
            if st_idx == 85:
                st_map = scene.queries.entity_states()["entity_states_3d"]
                last_station_visible_ids = {
                    eid for eid, st in st_map.items() if st["visibility"] in ("verified", "partial")
                }

        # Verify bounded capacity, positive LRU eviction, and strict protection of bound/held/active entities
        assert total_evicted >= 140, f"Expected >=140 evicted transient auto-entities across 425+ clusters, got {total_evicted}"
        rt = svc._scenes["v47_c7c_mobile_400"].runtime
        snap = rt.snapshot()
        assert len(snap.entity_states_3d) <= 256
        assert len(snap.entity_lifecycles) <= 256
        assert len(snap.entity_tracks_4d) <= 256
        assert "held_mug" in snap.entity_lifecycles and snap.entity_lifecycles["held_mug"].state == "held_by_effector"
        assert "bowl" in rt._store._aux_bound_entities
        assert len(last_station_visible_ids) >= 4
        for active_eid in last_station_visible_ids:
            assert active_eid in snap.entity_states_3d
        # Earliest stale transient auto-clusters were deterministically LRU-evicted
        assert "obj_1" not in snap.entity_states_3d and "obj_1" not in snap.entity_lifecycles

        # Also exercise track_step and track_step_fast at full 256-entity capacity (never SceneCapacityError)
        ts_res = scene.writer.track_step([f_st], observation_ns=90_000_000)
        assert "evicted_auto_entity_count" in ts_res["metrics"]
        tsf_res = scene.writer.track_step_fast([f_st], observation_ns=91_000_000)
        assert "evicted_auto_entity_count" in tsf_res["metrics"]
        snap_after_ts = rt.snapshot()
        assert len(snap_after_ts.entity_states_3d) <= 256
        assert len(snap_after_ts.entity_lifecycles) <= 256
        assert "held_mug" in snap_after_ts.entity_lifecycles
        assert "bowl" in rt._store._aux_bound_entities

        # Verify SceneStore STILL fails closed when >max_entities protected user-named entities are committed directly
        tiny_store = SceneStore("cap_check", max_entities=4)
        cur = tiny_store.snapshot().cursor
        with pytest.raises(SceneCapacityError):
            tiny_store.commit_bundle(
                cur,
                entity_lifecycles={
                    f"user_item_{i}": EntityLifecycleRecord(
                        entity_id=f"user_item_{i}",
                        state="in_fov_verified",
                        world_xyz_m=(0.1 * float(i), 0.0, 0.05),
                        last_verified_cursor=cur,
                    )
                    for i in range(5)
                },
            )
    finally:
        client.close()


def test_v47_es_ojb_viewpoint_invariant_revolute_static_subtraction_radial_continuity_and_bimodal() -> None:
    """es-ojb (P1): static side-wall subtraction, <5 deg viewpoint invariance, robot capsule filter, radial continuity & bimodal fail-closed."""
    hinge = (0.30, 0.20, 0.20)
    door_len = 0.22
    door_t = 0.022
    z_rng = (0.04, 0.36)

    # Static outer cabinet side wall sitting near hinge at ~105 deg (front-left) + rear cabinet side wall (-90 deg)
    # Without baseline static subtraction, shifting camera toward the side wall caused false-positive open (>100 deg)!
    front_side_wall = _door_rot_box(
        hinge[:2], 0.24, 0.024, z_rng, math.radians(-105.0), (135, 130, 125), "static_side_wall"
    )
    rear_side_wall = _door_rot_box(
        hinge[:2], 0.24, 0.024, z_rng, math.radians(90.0), (130, 125, 120), "rear_cabinet_wall"
    )
    closed_door = _door_rot_box(hinge[:2], door_len, door_t, z_rng, 0.0, (195, 155, 105), "door")
    # Open door swung 52 deg outward toward -Y (`angle = -52 deg`, toward camera!)
    open_door_52 = _door_rot_box(hinge[:2], door_len, door_t, z_rng, math.radians(-52.0), (195, 155, 105), "door")

    # Viewpoints simulating large lateral base translations (+/- 30 cm in X)
    vp_center = ((0.38, -0.52, 0.24), (0.38, 0.18, 0.20))
    vp_left = ((0.06, -0.48, 0.24), (0.36, 0.16, 0.20))
    vp_right = ((0.68, -0.48, 0.24), (0.36, 0.16, 0.20))

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Untouched closed door adjacent to static side walls across 3 widely separated viewpoints
        sc = client.open_scene("v47_ojb_cabinet")
        f_base, m_base = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=vp_center[0],
            target=vp_center[1],
            rot_boxes=[closed_door, front_side_wall, rear_side_wall],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        sc.writer.ingest_frames([f_base], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        ys_d, xs_d = np.nonzero(m_base["door"])
        reg = sc.writer.register_revolute_fixture(
            "right_door",
            camera_id="head",
            panel_pixel_uv=(int(np.median(xs_d)), int(np.median(ys_d))),
            hinge_xyz_m=hinge,
            hinge_axis="z",
            baseline_state="closed",
        )
        assert reg["registered"] is True

        closed_angles_deg: list[float] = []
        for idx_v, (cp, tgt) in enumerate((vp_center, vp_left, vp_right), start=1):
            f_v, _ = _render_boxes_and_rot_boxes(
                "head",
                cam_pos=cp,
                target=tgt,
                rot_boxes=[closed_door, front_side_wall, rear_side_wall],
                width=240,
                height=190,
                fx=270.0,
                fy=270.0,
                observation_ns=(idx_v + 1) * 1_000_000,
            )
            sc.writer.ingest_frames([f_v], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
            q_cl = sc.queries.revolute_articulation("right_door")
            assert q_cl["decision"] == "closed", f"Closed door false-reported open at vp {idx_v}: {q_cl}"
            ang_deg = math.degrees(abs(float(q_cl["opening_angle_rad"])))
            assert ang_deg <= 5.0, f"Closed door angle {ang_deg:.2f} deg exceeded 5 deg: {q_cl}"
            closed_angles_deg.append(ang_deg)
        assert (max(closed_angles_deg) - min(closed_angles_deg)) <= 5.0

        # (b) Door swung open 52 deg across 3 camera translations + robot arm inside the arc at -90 deg (masked by capsule!)
        arm_box = ((0.285, 0.315, 0.015, 0.045, 0.14, 0.26), (50, 90, 210), "robot_arm")
        arm_cap = Capsule3D((0.30, 0.015, 0.20), (0.30, 0.045, 0.20), 0.024)
        open_angles_deg: list[float] = []
        for idx_v, (cp, tgt) in enumerate((vp_center, vp_left, vp_right), start=1):
            f_op, _ = _render_boxes_and_rot_boxes(
                "head",
                cam_pos=cp,
                target=tgt,
                boxes=[arm_box],
                rot_boxes=[open_door_52, front_side_wall, rear_side_wall],
                width=240,
                height=190,
                fx=270.0,
                fy=270.0,
                observation_ns=(idx_v + 10) * 1_000_000,
            )
            sc.writer.ingest_frames(
                [f_op],
                plane_hint=PlaneHint.horizontal(0.0),
                robot_link_capsules_world=[arm_cap],
                enable_entity_graph=False,
            )
            q_op = sc.queries.revolute_articulation("right_door", robot_link_capsules_world=[arm_cap])
            assert q_op["decision"] == "open", f"Open 52 deg door failed at vp {idx_v}: {q_op}"
            ang_deg = math.degrees(abs(float(q_op["opening_angle_rad"])))
            assert abs(ang_deg - 52.0) <= 5.0, f"Expected ~52 deg at vp {idx_v}, got {ang_deg:.2f} deg: {q_op}"
            assert q_op["metrics"]["robot_capsule_filtered_points"] > 0
            open_angles_deg.append(ang_deg)
        assert (max(open_angles_deg) - min(open_angles_deg)) <= 5.0, open_angles_deg

        # (c) Disconnected small wall patch ONLY at r_lever (no radial continuity from hinge) -> fail closed `unknown`!
        # Register clean baseline with only closed door, then replace door with a tiny detached post at r_lever & 60 deg!
        sc_disc = client.open_scene("v47_ojb_disconnected")
        f_c0, m_c0 = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=vp_center[0],
            target=vp_center[1],
            rot_boxes=[closed_door],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        sc_disc.writer.ingest_frames([f_c0], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        ys_c0, xs_c0 = np.nonzero(m_c0["door"])
        assert sc_disc.writer.register_revolute_fixture(
            "door_disc",
            camera_id="head",
            panel_pixel_uv=(int(np.median(xs_c0)), int(np.median(ys_c0))),
            hinge_xyz_m=hinge,
            hinge_axis="z",
            baseline_state="closed",
        )["registered"]
        # Tiny detached post strictly at r_lever=0.11 m, angle=-60 deg (zero continuity from hinge!)
        px_d = hinge[0] + 0.11 * math.cos(math.radians(-60.0))
        py_d = hinge[1] + 0.11 * math.sin(math.radians(-60.0))
        detached_post = ((px_d - 0.015, px_d + 0.015, py_d - 0.015, py_d + 0.015, 0.04, 0.36), (140, 140, 140), "post")
        f_disc, _ = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=vp_center[0],
            target=vp_center[1],
            boxes=[detached_post],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=2_000_000,
        )
        sc_disc.writer.ingest_frames([f_disc], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        q_disc = sc_disc.queries.revolute_articulation("door_disc")
        assert q_disc["decision"] == "unknown", q_disc
        assert q_disc["reobservation_hint"] is not None

        # (d) Genuinely bimodal ambiguous continuous panels (two equal blades at -30 deg and -85 deg, neither at baseline) -> unknown!
        blade_a = _door_rot_box(hinge[:2], door_len, door_t, z_rng, math.radians(-30.0), (195, 155, 105), "b1")
        blade_b = _door_rot_box(hinge[:2], door_len, door_t, z_rng, math.radians(-85.0), (195, 155, 105), "b2")
        f_bimodal, _ = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=(0.56, -0.46, 0.24),
            target=(0.35, 0.08, 0.20),
            rot_boxes=[blade_a, blade_b],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=3_000_000,
        )
        sc_disc.writer.ingest_frames([f_bimodal], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        q_bi = sc_disc.queries.revolute_articulation("door_disc")
        assert q_bi["decision"] == "unknown", q_bi
        assert q_bi["reason"] == "revolute_panel_ambiguous_bimodal_clusters", q_bi
        assert q_bi["reobservation_hint"] is not None
    finally:
        client.close()


def test_v47_es_7vr_held_obb_spatial_cluster_exclusion_and_merged_region_free_space() -> None:
    """es-7vr (P1): spatial held-OBB cluster exclusion across ID churn + merged-region free-space fusion when shadowed."""
    client = SceneClient.in_process(SceneService())
    try:
        # --- Part (a): Re-clustered auto-entity `obj_*` overlapping rigidly transformed held_obb at waypoints[0] ---
        # Bowl carried near TCP=(0.18, 0.0, 0.28), shifted 1.8 cm downward in live depth (re-clustered as `obj_0`, NOT `bowl`!)
        held_bowl_live = ((0.125, 0.235, -0.055, 0.055, 0.205, 0.275), (210, 120, 70), "live_bowl")
        far_wall = ((0.44, 0.48, -0.14, 0.14, 0.0, 0.40), (90, 120, 180), "far_wall")
        f_held, _ = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=(0.25, -0.58, 0.42),
            target=(0.28, 0.0, 0.22),
            boxes=[held_bowl_live, far_wall],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        sc_h = client.open_scene("v47_7vr_held_spatial")
        sc_h.writer.ingest_frames(
            [f_held],
            plane_hint=PlaneHint.horizontal(0.0),
            enable_entity_graph=True,
            enable_clearance_field=True,
        )
        # Confirm live bowl was auto-clustered as `obj_*` (NOT `bowl`!)
        ents = sc_h.queries.entity_states()["entity_states_3d"]
        assert "bowl" not in ents and any(k.startswith("obj_") for k in ents), ents

        tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), 0.016)
        held_obb_local = OrientedBox3D(
            center_xyz_m=(0.0, 0.0, -0.025),
            extents_xyz_m=(0.10, 0.10, 0.065),
            rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            principal_axis_xyz=(1.0, 0.0, 0.0),
            up_alignment_cos=0.0,
        )

        # Short forward sweep into open air: MUST be `clear` (zero self-block from re-clustered `obj_*`!)
        sw_clear = sc_h.queries.swept_clearance(
            [_pose_at((0.18, 0.0, 0.28)), _pose_at((0.28, 0.0, 0.28))],
            tool_cap,
            held_obb_local,
            held_entity_ids=("bowl",),
            held_obb_frame="tool",
            unknown_policy="conservative",
        )
        assert sw_clear["decision"] == "clear", sw_clear
        assert len(sw_clear["metrics"]["spatial_excluded_held_entity_ids"]) >= 1
        assert sw_clear["metrics"]["excluded_held_voxel_count"] > 0

        # Longer sweep colliding with real `far_wall` at x=0.44: MUST still strictly return `blocked`!
        sw_blk = sc_h.queries.swept_clearance(
            [_pose_at((0.18, 0.0, 0.28)), _pose_at((0.42, 0.0, 0.28))],
            tool_cap,
            held_obb_local,
            held_entity_ids=("bowl",),
            held_obb_frame="tool",
            unknown_policy="conservative",
        )
        assert sw_blk["decision"] == "blocked", sw_blk

        # --- Part (b): Recessed cavity shadowed after `merge_region_observation` (`use_merged_region_memory=True` vs `False`) ---
        # Deep bin/shelf cavity x=[0.14, 0.36], y=[-0.10, 0.10], floor=0.0, tall rim=0.14
        bx0, bx1, by0, by1 = 0.14, 0.36, -0.10, 0.10
        wt = 0.016
        bin_walls = [
            ((bx0, bx1, by0, by0 + wt, 0.0, 0.14), (95, 115, 155), "wall"),
            ((bx0, bx1, by1 - wt, by1, 0.0, 0.14), (95, 115, 155), "wall"),
            ((bx0, bx0 + wt, by0 + wt, by1 - wt, 0.0, 0.14), (95, 115, 155), "wall"),
            ((bx1 - wt, bx1, by0 + wt, by1 - wt, 0.0, 0.14), (95, 115, 155), "wall"),
        ]
        # Low oblique fixed camera cannot see inside the tall-walled recessed cavity (occluded by front wall!)
        f_fixed, _ = _render_boxes_and_rot_boxes(
            "fixed_head",
            cam_pos=(0.25, -0.45, 0.24),
            target=(0.25, 0.0, 0.08),
            boxes=bin_walls,
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        # Close-up overhead wrist camera peeks straight into the empty cavity!
        f_wrist_empty, _ = _render_boxes_and_rot_boxes(
            "wrist",
            cam_pos=(0.25, 0.0, 0.42),
            target=(0.25, 0.0, 0.0),
            boxes=bin_walls,
            width=200,
            height=170,
            fx=250.0,
            fy=250.0,
            mount="wrist",
            observation_ns=2_000_000,
        )
        sc_m = client.open_scene("v47_7vr_merged_cavity")
        sc_m.writer.ingest_frames([f_fixed], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        sc_m.writer.register_receptacle(
            "fridge_shelf",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.14,
            wall_peel_m=0.018,
        )
        # Merge close-up unobstructed wrist scan into `fridge_shelf`
        m_res = sc_m.writer.merge_region_observation(
            "fridge_shelf",
            [f_wrist_empty],
            update_clearance_field=True,
            update_entity_graph=False,
        )
        assert m_res["visible_cavity_fraction"] >= 0.85, m_res

        # Re-ingest ONLY the fixed oblique camera (recessed interior is now shadowed from fixed camera!)
        f_fixed_2, _ = _render_boxes_and_rot_boxes(
            "fixed_head",
            cam_pos=(0.25, -0.45, 0.24),
            target=(0.25, 0.0, 0.08),
            boxes=bin_walls,
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=3_000_000,
        )
        sc_m.writer.ingest_frames([f_fixed_2], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)

        # Swept insertion down into the shadowed recessed cavity (z=0.12 -> z=0.04)
        ins_wps = [_pose_at((0.25, 0.0, 0.12)), _pose_at((0.25, 0.0, 0.04))]
        ins_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.014)

        # With use_merged_region_memory=False -> strictly fail-closed `unknown` (cavity shadowed!)
        sw_nomem = sc_m.queries.swept_clearance(ins_wps, ins_cap, use_merged_region_memory=False)
        assert sw_nomem["decision"] == "unknown", sw_nomem
        assert sw_nomem["metrics"]["used_merged_region_memory"] is False

        # With use_merged_region_memory=True (default) -> `clear` using persisted calibrated wrist views (fabricated_depth=False)!
        sw_mem = sc_m.queries.swept_clearance(ins_wps, ins_cap, use_merged_region_memory=True)
        assert sw_mem["decision"] == "clear", sw_mem
        assert sw_mem["metrics"]["used_merged_region_memory"] is True
        assert sw_mem["metrics"]["merged_region_free_probes"] > 0
        assert "fridge_shelf" in sw_mem["metrics"]["merged_region_ids_used"]
        assert sw_mem["metrics"]["fabricated_depth"] is False

        # Now place a REAL obstacle inside the cavity during close-up merge -> MUST strictly return `blocked`!
        inner_obs = ((0.22, 0.28, -0.03, 0.03, 0.0, 0.085), (210, 60, 50), "inner_obs")
        f_wrist_occ, _ = _render_boxes_and_rot_boxes(
            "wrist",
            cam_pos=(0.25, 0.0, 0.42),
            target=(0.25, 0.0, 0.0),
            boxes=[*bin_walls, inner_obs],
            width=200,
            height=170,
            fx=250.0,
            fy=250.0,
            mount="wrist",
            observation_ns=4_000_000,
        )
        sc_m.writer.merge_region_observation(
            "fridge_shelf",
            [f_wrist_occ],
            replace=True,
            update_clearance_field=True,
            update_entity_graph=False,
        )
        sw_occ = sc_m.queries.swept_clearance(ins_wps, ins_cap, use_merged_region_memory=True)
        assert sw_occ["decision"] == "blocked", sw_occ
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [False, True])
def test_v47_http_shm_and_binary_wire_parity(use_shm: bool) -> None:
    """Live SceneHTTPServer POSIX SHM & binary wire parity for es-c7c, es-ojb, and es-7vr."""
    hinge = (0.30, 0.20, 0.20)
    z_rng = (0.04, 0.36)
    front_side_wall = _door_rot_box(hinge[:2], 0.24, 0.024, z_rng, math.radians(-105.0), (135, 130, 125), "wall")
    closed_door = _door_rot_box(hinge[:2], 0.22, 0.022, z_rng, 0.0, (195, 155, 105), "door")

    f_d0, m_d0 = _render_boxes_and_rot_boxes(
        "head",
        cam_pos=(0.38, -0.52, 0.24),
        target=(0.38, 0.18, 0.20),
        rot_boxes=[closed_door, front_side_wall],
        width=220,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=1_000_000,
    )
    f_d1, _ = _render_boxes_and_rot_boxes(
        "head",
        cam_pos=(0.08, -0.48, 0.24),
        target=(0.36, 0.16, 0.20),
        rot_boxes=[closed_door, front_side_wall],
        width=220,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=2_000_000,
    )

    bx0, bx1, by0, by1 = 0.14, 0.36, -0.10, 0.10
    wt = 0.016
    bin_walls = [
        ((bx0, bx1, by0, by0 + wt, 0.0, 0.14), (95, 115, 155), "wall"),
        ((bx0, bx1, by1 - wt, by1, 0.0, 0.14), (95, 115, 155), "wall"),
        ((bx0, bx0 + wt, by0 + wt, by1 - wt, 0.0, 0.14), (95, 115, 155), "wall"),
        ((bx1 - wt, bx1, by0 + wt, by1 - wt, 0.0, 0.14), (95, 115, 155), "wall"),
    ]
    f_fix, _ = _render_boxes_and_rot_boxes(
        "fixed_head",
        cam_pos=(0.25, -0.45, 0.24),
        target=(0.25, 0.0, 0.08),
        boxes=bin_walls,
        width=220,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=1_000_000,
    )
    f_w, _ = _render_boxes_and_rot_boxes(
        "wrist",
        cam_pos=(0.25, 0.0, 0.42),
        target=(0.25, 0.0, 0.0),
        boxes=bin_walls,
        width=180,
        height=150,
        fx=230.0,
        fy=230.0,
        mount="wrist",
        observation_ns=2_000_000,
    )

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            # 1. es-c7c telemetry field over HTTP
            sc_d = client.open_scene(f"v47_http_door_{int(use_shm)}")
            ing0 = sc_d.writer.ingest_frames([f_d0], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
            assert "evicted_auto_entity_count" in ing0 and ing0["evicted_auto_entity_count"] == 0

            # 2. es-ojb over HTTP: closed door + static side wall across lateral camera translation
            ys_d, xs_d = np.nonzero(m_d0["door"])
            assert sc_d.writer.register_revolute_fixture(
                "cab_door",
                camera_id="head",
                panel_pixel_uv=(int(np.median(xs_d)), int(np.median(ys_d))),
                hinge_xyz_m=hinge,
                hinge_axis="z",
                baseline_state="closed",
            )["registered"]
            sc_d.writer.ingest_frames([f_d1], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
            q_d = sc_d.queries.revolute_articulation("cab_door")
            assert q_d["decision"] == "closed", q_d
            assert math.degrees(abs(float(q_d["opening_angle_rad"]))) <= 5.0
            assert q_d["metrics"]["baseline_static_subtracted_points"] > 0

            # 3. es-7vr over HTTP: merged-region free-space fusion (`use_merged_region_memory=True` vs `False`)
            sc_m = client.open_scene(f"v47_http_cav_{int(use_shm)}")
            sc_m.writer.ingest_frames([f_fix], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            sc_m.writer.register_receptacle(
                "shelf",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.14,
                wall_peel_m=0.018,
            )
            sc_m.writer.merge_region_observation("shelf", [f_w], update_clearance_field=True, update_entity_graph=False)
            ins_wps = [_pose_at((0.25, 0.0, 0.12)), _pose_at((0.25, 0.0, 0.04))]
            ins_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.014)
            sw_off = sc_m.queries.swept_clearance(ins_wps, ins_cap, use_merged_region_memory=False)
            assert sw_off["decision"] == "unknown", sw_off
            sw_on = sc_m.queries.swept_clearance(ins_wps, ins_cap, use_merged_region_memory=True)
            assert sw_on["decision"] == "clear", sw_on
            assert sw_on["metrics"]["used_merged_region_memory"] is True
            assert sw_on["metrics"]["fabricated_depth"] is False
        finally:
            client.close()
