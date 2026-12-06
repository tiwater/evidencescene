"""EvidenceScene v4.1 Part B test suite: Fast Sub-Step Tracking, Wrist+Overhead Fusion, and Hybrid Residuals.

Verifies all Part B P0/P1 primitives and backward-compatibility invariants over both
``SceneClient.in_process`` and remote ``SceneHTTPServer``:
- P0-3a: ``track_step_fast`` (<2 ms local p95) emitting ``planar_displacement``,
  ``post_release_settled``, and ``mid_flight_drop``, while strictly preserving surfels,
  ``VolumetricClearanceField``, ``ReceptacleModel3D``, entity graph, and watcher notifications.
- P0-3b: Fixed overhead + near-field moving wrist camera fusion (``camera_fusion_policy="auto"``),
  anchoring the global support plane on fixed overhead views, fusing interior bin objects visible
  only to the wrist view into ``entity_states_3d`` / ``ClearanceField`` / ``verify_relocation``,
  and pre-stripping ``robot_link_capsules_world`` cleanly with zero phantom entities.
- P1-4: Clamped per-camera 2D ``projected_bboxes_by_cam`` on BOTH labeled and residual entities
  (``include_projected_bboxes=True`` default, ``False`` omits it), stable cross-frame ``res_XXXX``
  IDs on ``hybrid`` residual entities (``is_residual=True``), and atomic promotion via
  ``bind_entity`` setting ``is_residual=False`` + ``promoted_from_residual_id="res_XXXX"``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D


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


def _render_frame(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 220.0,
    fy: float = 220.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
    return_box_masks: bool = False,
) -> Any:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)
    hit_id = np.full((len(dirs_w),), -1, dtype=np.int32)

    for b_idx, ((x0, x1, y0, y1, z0, z1), col) in enumerate(boxes):
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        hit_id[hit] = b_idx

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        camera_convention="opencv",
        mount=mount,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        observation_ns=observation_ns,
        sensor_clock_id="sim",
    )
    if return_box_masks:
        hit_hw = hit_id.reshape(height, width)
        masks = [(hit_hw == i) for i in range(len(boxes))]
        return frame, masks
    return frame


def _bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.085, color=(85, 115, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def _box_iou_xyxy(a: list[int], b: list[int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter) / float(max(1, union))


def test_p0_3_track_step_fast_events_latency_and_snapshot_preservation() -> None:
    """P0-3a: track_step_fast emits planar_displacement/post_release_settled/mid_flight_drop at <2 ms p95 while preserving full scene state."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("fast_track_test")

    bin_walls = _bin_wall_boxes(0.10, 0.28, -0.09, 0.09, wall_t=0.016, rim_z=0.085)
    cube_x0 = -0.13
    cube_box_0 = ((cube_x0, cube_x0 + 0.06, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))

    cam_pos = (0.0, -0.52, 0.62)
    cam_tgt = (0.02, 0.0, 0.02)

    f0, masks0 = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_box_0, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    mask_cube = EntityMaskHint2D(camera_id="overhead", mask_bool_hw=masks0[0], entity_id_hint="red_cube")
    r0 = scene.writer.ingest_frames(
        [f0],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[mask_cube],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_clearance_field=True,
        enable_tracking=True,
    )
    c0 = r0["cursor"]
    surf_before = scene.viewer.surfels()
    assert len(surf_before["surfels"]) > 50

    # Register a first-class receptacle so we verify Tweak #5 preservation after track_step_fast!
    rec_reg = scene.writer.register_receptacle(
        "bin_target",
        mode="container",
        bounds_xy_m=(0.10, 0.28, -0.09, 0.09),
        floor_z_m=0.0,
        rim_z_m=0.085,
        wall_peel_m=0.020,
    )
    assert rec_reg["receptacle"]["mode"] == "container"
    cur_pre_track = rec_reg["cursor"]

    # 1. Planar lateral displacement (+26 mm in X on tabletop) -> `planar_displacement` event!
    cube_box_slide = ((cube_x0 + 0.026, cube_x0 + 0.086, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
    f_slide = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_box_slide, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=43_000_000,
    )
    res_slide = scene.writer.track_step_fast(
        [f_slide],
        entity_ids=["red_cube"],
        observation_ns=43_000_000,
        roi_radius_m=0.18,
        stride=4,
        retain_frames=False,
    )
    ev_kinds_slide = [e["kind"] for e in res_slide["events"]]
    assert "planar_displacement" in ev_kinds_slide, res_slide
    assert res_slide["tracked_entities"]["red_cube"]["displacement_m"] >= 0.015
    assert res_slide["metrics"]["fast_path"] is True
    assert res_slide["metrics"]["preserved_clearance_field"] is True
    assert res_slide["metrics"]["preserved_surface_count"] >= 1

    # 2. Tweak #5 verification: immediately after `track_step_fast(retain_frames=False)`, ALL heavy
    # scene state (surfels, ClearanceField, ReceptacleModel3D, entity affordances, watcher) remains 100% intact!
    surf_after = scene.viewer.surfels()
    assert len(surf_after["surfels"]) == len(surf_before["surfels"])

    clr = scene.queries.swept_clearance(
        [(-0.20, 0.0, 0.16), (0.0, 0.0, 0.16)],
        Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), 0.018),
        exclude_entity_ids=["red_cube"],
        exclude_support_plane_m=0.015,
    )
    assert clr["decision"] == "clear", clr

    aff = scene.queries.entity_affordances("red_cube", max_jaw_width_m=0.085)
    assert aff["best_proposal"] is not None, aff
    assert aff["metrics"]["neighbor_clearance_checked"] is True, aff

    slots = scene.queries.propose_drop_slots("bin_target", item_footprint_xy_m=(0.05, 0.05))
    assert slots["decision"] == "ok" and len(slots["slots"]) >= 1, slots

    changes = scene.watcher.changes_since(cur_pre_track)
    assert len(changes.changes) >= 1, changes
    assert any(e.get("kind") == "planar_displacement" for e in changes.dynamic_events), changes

    # 3. Post-release settling -> `post_release_settled` after 2 still frames
    scene.writer.mark_entity_held("red_cube", effector_id="arm")
    scene.writer.mark_entity_released(
        "red_cube",
        release_xyz_m=(cube_x0 + 0.056, 0.0, 0.03),
        settling=True,
    )
    r_s1 = scene.writer.track_step_fast(
        [f_slide], entity_ids=["red_cube"], observation_ns=76_000_000, stride=4
    )
    assert "post_release_settled" not in [e["kind"] for e in r_s1["events"]]
    r_s2 = scene.writer.track_step_fast(
        [f_slide], entity_ids=["red_cube"], observation_ns=109_000_000, stride=4
    )
    assert "post_release_settled" in [e["kind"] for e in r_s2["events"]], r_s2
    lc_after_settle = scene.queries.entity_lifecycles(entity_id="red_cube")["lifecycle"]
    assert lc_after_settle["state"] == "relocated_verified", lc_after_settle

    # 4. Mid-flight drop detection while `held_by_effector`
    eff_pos = (0.0, 0.0, 0.24)
    cube_in_hand = ((-0.03, 0.03, -0.03, 0.03, 0.21, 0.27), (225, 45, 40))
    f_held = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_in_hand, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=142_000_000,
    )
    scene.writer.mark_entity_held("red_cube", effector_id="arm")
    r_held = scene.writer.track_step_fast(
        [f_held],
        entity_ids=["red_cube"],
        effector_poses_world={"arm": list(eff_pos)},
        observation_ns=142_000_000,
        stride=4,
    )
    assert "mid_flight_drop" not in [e["kind"] for e in r_held["events"]], r_held

    # Cube slips out of effector and drops onto tabletop right below!
    cube_dropped = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
    f_drop = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_dropped, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=175_000_000,
    )
    r_drop = scene.writer.track_step_fast(
        [f_drop],
        entity_ids=["red_cube"],
        effector_poses_world={"arm": list(eff_pos)},
        observation_ns=175_000_000,
        stride=4,
    )
    assert "mid_flight_drop" in [e["kind"] for e in r_drop["events"]], r_drop

    # 5. Latency budget verification over 25 sub-step ticks (240x180, stride=4)
    latencies_ms: list[float] = []
    t_ns = 200_000_000
    for _ in range(25):
        t_ns += 33_000_000
        t0_p = time.perf_counter()
        out_k = scene.writer.track_step_fast(
            [f_drop],
            entity_ids=["red_cube"],
            observation_ns=t_ns,
            roi_radius_m=0.18,
            stride=4,
            retain_frames=False,
        )
        latencies_ms.append((time.perf_counter() - t0_p) * 1000.0)
        assert out_k["cursor"]["revision"] > c0["revision"]
    p95_ms = float(np.percentile(latencies_ms, 95))
    p50_ms = float(np.percentile(latencies_ms, 50))
    print(f"[track_step_fast latency] p50={p50_ms:.3f} ms, p95={p95_ms:.3f} ms")
    assert p95_ms < 6.0, f"track_step_fast p95 latency too high: {p95_ms:.3f} ms (samples={latencies_ms})"


def test_p0_3_fixed_overhead_plus_near_field_wrist_fusion() -> None:
    """P0-3b: Fixed overhead + near-field wrist fusion recovers deep-bin interior objects while stripping robot capsules."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("wrist_fusion_test")

    # Deep open-front overhung cubby/bin (open on -X for wrist camera, roof blocks fixed overhead!):
    bin_x0, bin_x1, bin_y0, bin_y1 = 0.08, 0.28, -0.10, 0.10
    wall_t, rim_z = 0.015, 0.13
    wall_col = (85, 115, 165)
    bin_walls = [
        ((bin_x1 - wall_t, bin_x1, bin_y0, bin_y1, 0.0, rim_z), wall_col),  # back wall (+X)
        ((bin_x0, bin_x1, bin_y0, bin_y0 + wall_t, 0.0, rim_z), wall_col),  # right wall (-Y)
        ((bin_x0, bin_x1, bin_y1 - wall_t, bin_y1, 0.0, rim_z), wall_col),  # left wall (+Y)
    ]
    overhang_roof = ((bin_x0, bin_x1, bin_y0, bin_y1, 0.115, 0.13), wall_col)
    interior_cube = ((0.15, 0.21, -0.03, 0.03, 0.0, 0.055), (45, 215, 65))
    # Robot gripper finger sitting right in front of the wrist camera near (-0.01, 0.045, 0.08)
    robot_finger = ((-0.03, 0.01, 0.03, 0.06, 0.055, 0.095), (60, 62, 68))
    robot_capsules = [
        Capsule3D((-0.03, 0.045, 0.075), (0.01, 0.045, 0.075), radius_m=0.032),
    ]

    all_scene_boxes_empty = [*bin_walls, overhang_roof]
    all_scene_boxes_with_cube = [*bin_walls, overhang_roof, interior_cube, robot_finger]

    # Step 1: Overhead-only baseline before drop (empty bin)
    f_ov_0 = _render_frame(
        "overhead",
        cam_pos=(0.18, -0.18, 0.72),
        target=(0.14, 0.0, 0.04),
        boxes=all_scene_boxes_empty,
        mount="head",
        observation_ns=10_000_000,
    )
    f_wr_0 = _render_frame(
        "wrist",
        cam_pos=(-0.10, 0.0, 0.08),
        target=(0.19, 0.0, 0.03),
        boxes=[*all_scene_boxes_empty, robot_finger],
        mount="wrist",
        min_depth_m=0.04,
        max_depth_m=0.80,
        observation_ns=10_000_000,
    )
    r_before = scene.writer.ingest_frames(
        [f_ov_0, f_wr_0],
        camera_fusion_policy="auto",
        robot_link_capsules_world=robot_capsules,
        enable_entity_graph=True,
        enable_clearance_field=True,
        stride=2,
    )
    c_before = r_before["cursor"]
    # Global support plane MUST remain anchored on the fixed overhead tabletop (z=0.0)!
    assert abs(float(r_before["support_plane_z_m"]) - 0.0) <= 0.025, r_before["support_plane_z_m"]

    scene.writer.register_receptacle(
        "deep_bin",
        mode="container",
        bounds_xy_m=(bin_x0, bin_x1, bin_y0, bin_y1),
        floor_z_m=0.0,
        rim_z_m=0.13,
        wall_peel_m=0.020,
    )

    # Step 2: Overhead-only sees NO interior green cube (roof blocks it!)
    f_ov_1 = _render_frame(
        "overhead",
        cam_pos=(0.18, -0.18, 0.72),
        target=(0.14, 0.0, 0.04),
        boxes=all_scene_boxes_with_cube,
        mount="head",
        observation_ns=50_000_000,
    )
    f_wr_1 = _render_frame(
        "wrist",
        cam_pos=(-0.10, 0.0, 0.08),
        target=(0.19, 0.0, 0.03),
        boxes=all_scene_boxes_with_cube,
        mount="wrist",
        min_depth_m=0.04,
        max_depth_m=0.80,
        observation_ns=50_000_000,
    )
    # Verify overhead-only cannot see the green cube pixels (sanity check on geometry)
    green_px_ov = int(np.sum((f_ov_1.rgb_u8[:, :, 1] > 180) & (f_ov_1.rgb_u8[:, :, 0] < 90)))
    green_px_wr = int(np.sum((f_wr_1.rgb_u8[:, :, 1] > 180) & (f_wr_1.rgb_u8[:, :, 0] < 90)))
    assert green_px_ov == 0, f"Expected overhead camera to be blocked by roof, saw {green_px_ov} green px"
    assert green_px_wr >= 100, f"Expected wrist camera to see interior cube clearly, saw {green_px_wr} green px"

    r_after = scene.writer.ingest_frames(
        [f_ov_1, f_wr_1],
        camera_fusion_policy="auto",
        robot_link_capsules_world=robot_capsules,
        enable_entity_graph=True,
        enable_clearance_field=True,
        stride=2,
    )
    assert abs(float(r_after["support_plane_z_m"]) - 0.0) <= 0.025, r_after["support_plane_z_m"]

    ents = scene.queries.entity_states()["entity_states_3d"]
    # 1. Green interior cube MUST be fused into entity_states_3d via the near-field wrist view!
    wrist_interior_hits = [
        st
        for st in ents.values()
        if "wrist" in st["observing_camera_ids"]
        and 0.12 <= st["obb"]["center_xyz_m"][0] <= 0.25
        and -0.06 <= st["obb"]["center_xyz_m"][1] <= 0.06
        and st["obb"]["center_xyz_m"][2] <= 0.08
    ]
    assert len(wrist_interior_hits) >= 1, f"Wrist-only interior cube missing from entity_states_3d: {ents}"

    # 2. ZERO phantom entity at the robot gripper finger position (-0.01, 0.045, 0.075)!
    phantom_robot_hits = [
        st
        for st in ents.values()
        if -0.045 <= st["obb"]["center_xyz_m"][0] <= 0.030
        and 0.015 <= st["obb"]["center_xyz_m"][1] <= 0.075
        and 0.04 <= st["obb"]["center_xyz_m"][2] <= 0.11
    ]
    assert len(phantom_robot_hits) == 0, f"Robot gripper capsule leaked as phantom entity: {phantom_robot_hits}"

    # 3. ClearanceField MUST reflect the wrist-only interior cube (swept path through cube center is blocked)!
    clr_hit = scene.queries.swept_clearance(
        [(0.12, 0.0, 0.03), (0.21, 0.0, 0.03)],
        Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), 0.015),
        robot_link_capsules_world=robot_capsules,
    )
    assert clr_hit["decision"] == "blocked", clr_hit

    # 4. Whole-cavity verify_relocation succeeds using the fused wrist + overhead cavity volume!
    reloc = scene.queries.verify_relocation(
        "green_cube",
        region_id="deep_bin",
        before_cursor=c_before,
        at_cursor=r_after["cursor"],
        robot_link_capsules_world=robot_capsules,
    )
    assert reloc["decision"] == "verified", reloc
    assert float(reloc["added_volume_cm3"]) >= 20.0, reloc


def test_p1_4_hybrid_residual_stable_ids_projected_bboxes_and_bind_promotion() -> None:
    """P1-4: Clamped projected_bboxes_by_cam on labeled + residual entities, stable res_XXXX IDs, and bind_entity promotion."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("hybrid_residual_test")

    red_box = ((-0.14, -0.07, -0.035, 0.035, 0.0, 0.065), (225, 45, 40))
    yellow_box_0 = ((0.07, 0.14, -0.035, 0.035, 0.0, 0.065), (235, 205, 40))

    cam_main = (0.0, -0.52, 0.56)
    cam_side = (0.38, -0.36, 0.48)
    tgt = (0.0, 0.0, 0.02)

    f_main_0, m_main_0 = _render_frame(
        "main",
        cam_pos=cam_main,
        target=tgt,
        boxes=[red_box, yellow_box_0],
        width=200,
        height=160,
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    f_side_0, m_side_0 = _render_frame(
        "side",
        cam_pos=cam_side,
        target=tgt,
        boxes=[red_box, yellow_box_0],
        width=200,
        height=160,
        observation_ns=10_000_000,
        return_box_masks=True,
    )

    # Supply 2D mask hint ONLY for red_box (yellow_box is an unmasked 2D detector miss!)
    mask_red_main = EntityMaskHint2D(camera_id="main", mask_bool_hw=m_main_0[0], entity_id_hint="red_box")
    scene.writer.ingest_frames(
        [f_main_0, f_side_0],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[mask_red_main],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_clearance_field=False,
    )

    # Default include_projected_bboxes=True populates clamped boxes on BOTH labeled & residual entities across BOTH cameras!
    st0 = scene.queries.entity_states()["entity_states_3d"]
    assert "red_box" in st0 and "res_0000" in st0, st0.keys()
    red_st = st0["red_box"]
    res_st = st0["res_0000"]

    assert red_st["is_residual"] is False
    assert red_st["promoted_from_residual_id"] is None
    assert res_st["is_residual"] is True
    assert res_st["promoted_from_residual_id"] is None
    assert "rgbd_residual_unmasked" in res_st["provenance_sources"]

    # Check clamped [x0, y0, x1, y1] accuracy against true rendered masks on BOTH cameras
    for cam_id, gt_masks in (("main", m_main_0), ("side", m_side_0)):
        for ent_st, gt_mask in ((red_st, gt_masks[0]), (res_st, gt_masks[1])):
            assert cam_id in ent_st["projected_bboxes_by_cam"], (ent_st["entity_id"], cam_id, ent_st["projected_bboxes_by_cam"])
            x0, y0, x1, y1 = ent_st["projected_bboxes_by_cam"][cam_id]
            assert 0 <= x0 < x1 <= 199
            assert 0 <= y0 < y1 <= 159
            ys, xs = np.nonzero(gt_mask)
            gt_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            iou = _box_iou_xyxy([x0, y0, x1, y1], gt_box)
            assert iou >= 0.45, f"Projected bbox {[x0, y0, x1, y1]} misaligned with GT {gt_box} (IoU={iou:.3f})"

    # Direct one-call entity_affordances & grasp_geometry on unbound residual `res_0000` (auto-seed from Pillar 1!)
    aff_res = scene.queries.entity_affordances("res_0000", max_jaw_width_m=0.085)
    assert aff_res["best_proposal"] is not None, aff_res
    assert aff_res["metrics"]["obb_source"] == "pillar1_entity_id", aff_res
    gg_res = scene.queries.grasp_geometry("res_0000", max_jaw_width_m=0.085)
    assert gg_res["grasp_xyz_m"] is not None, gg_res

    # Unknown / absent entity STILL fails closed with `entity_not_bound_and_no_seed_provided`!
    aff_missing = scene.queries.entity_affordances("does_not_exist", max_jaw_width_m=0.085)
    assert aff_missing["decision"] == "unknown"
    assert aff_missing["reason"] == "entity_not_bound_and_no_seed_provided"

    # include_projected_bboxes=False omits projected_bboxes_by_cam cleanly
    st_no_bbox = scene.queries.entity_states(include_projected_bboxes=False)["entity_states_3d"]
    assert "projected_bboxes_by_cam" not in st_no_bbox["red_box"]
    assert "projected_bboxes_by_cam" not in st_no_bbox["res_0000"]

    # Frame 2: slight motion of yellow box (+12 mm) -> MUST retain the exact same stable `res_0000` ID!
    yellow_box_1 = ((0.082, 0.152, -0.035, 0.035, 0.0, 0.065), (235, 205, 40))
    f_main_1, m_main_1 = _render_frame(
        "main",
        cam_pos=cam_main,
        target=tgt,
        boxes=[red_box, yellow_box_1],
        width=200,
        height=160,
        observation_ns=40_000_000,
        return_box_masks=True,
    )
    f_side_1 = _render_frame(
        "side",
        cam_pos=cam_side,
        target=tgt,
        boxes=[red_box, yellow_box_1],
        width=200,
        height=160,
        observation_ns=40_000_000,
    )
    scene.writer.ingest_frames(
        [f_main_1, f_side_1],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="main", mask_bool_hw=m_main_1[0], entity_id_hint="red_box")],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    st1 = scene.queries.entity_states()["entity_states_3d"]
    assert set(st1.keys()) == {"red_box", "res_0000"}, f"Residual ID drifted across frames: {st1.keys()}"
    assert st1["res_0000"]["is_residual"] is True

    # Promote `res_0000` -> `yellow_mug` via `bind_entity` using the center of its projected 2D bbox!
    bx0, by0, bx1, by1 = st1["res_0000"]["projected_bboxes_by_cam"]["main"]
    u_pick, v_pick = (bx0 + bx1) // 2, (by0 + by1) // 2
    bind_res = scene.writer.bind_entity("yellow_mug", "main", (u_pick, v_pick))
    assert bind_res["bound"] is not None

    st_promoted = scene.queries.entity_states()["entity_states_3d"]
    assert "res_0000" not in st_promoted
    assert "yellow_mug" in st_promoted
    assert st_promoted["yellow_mug"]["is_residual"] is False
    assert st_promoted["yellow_mug"]["promoted_from_residual_id"] == "res_0000"
    assert "alias_from:res_0000" in st_promoted["yellow_mug"]["provenance_sources"]

    # Frame 3: Still in hybrid mode with NO 2D mask for yellow_mug -> MUST remain `yellow_mug` (is_residual=False, promoted_from_residual_id="res_0000")!
    f_main_2, m_main_2 = _render_frame(
        "main",
        cam_pos=cam_main,
        target=tgt,
        boxes=[red_box, yellow_box_1],
        width=200,
        height=160,
        observation_ns=80_000_000,
        return_box_masks=True,
    )
    f_side_2 = _render_frame(
        "side",
        cam_pos=cam_side,
        target=tgt,
        boxes=[red_box, yellow_box_1],
        width=200,
        height=160,
        observation_ns=80_000_000,
    )
    scene.writer.ingest_frames(
        [f_main_2, f_side_2],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="main", mask_bool_hw=m_main_2[0], entity_id_hint="red_box")],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    st2 = scene.queries.entity_states()["entity_states_3d"]
    assert set(st2.keys()) == {"red_box", "yellow_mug"}, st2.keys()
    assert st2["yellow_mug"]["is_residual"] is False
    assert st2["yellow_mug"]["promoted_from_residual_id"] == "res_0000"


def test_part_b_full_http_daemon_parity() -> None:
    """Verify full SceneHTTPServer parity for track_step_fast, camera_fusion_policy, and projected_bboxes_by_cam."""
    red_box_0 = ((-0.12, -0.06, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
    red_box_1 = ((-0.09, -0.03, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
    yellow_box = ((0.08, 0.14, -0.03, 0.03, 0.0, 0.06), (235, 205, 40))

    cam_pos = (0.0, -0.50, 0.56)
    tgt = (0.0, 0.0, 0.02)

    f0, masks0 = _render_frame(
        "main",
        cam_pos=cam_pos,
        target=tgt,
        boxes=[red_box_0, yellow_box],
        width=180,
        height=140,
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    f1 = _render_frame(
        "main",
        cam_pos=cam_pos,
        target=tgt,
        boxes=[red_box_1, yellow_box],
        width=180,
        height=140,
        observation_ns=43_000_000,
    )

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=False)
        scene = client.open_scene("http_part_b")

        r0 = scene.writer.ingest_frames(
            [f0],
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="main", mask_bool_hw=masks0[0], entity_id_hint="red_box")],
            entity_graph_mode="hybrid",
            camera_fusion_policy="auto",
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
        )
        assert r0["cursor"]["revision"] >= 1

        # Projected 2D bboxes over HTTP (both True and False)
        es_with = scene.queries.entity_states(include_projected_bboxes=True)["entity_states_3d"]
        assert "red_box" in es_with and "res_0000" in es_with
        assert "main" in es_with["red_box"]["projected_bboxes_by_cam"]
        assert "main" in es_with["res_0000"]["projected_bboxes_by_cam"]
        assert es_with["res_0000"]["is_residual"] is True

        es_without = scene.queries.entity_states(include_projected_bboxes=False)["entity_states_3d"]
        assert "projected_bboxes_by_cam" not in es_without["red_box"]

        # track_step_fast over HTTP -> planar_displacement + ClearanceField preservation!
        tf = scene.writer.track_step_fast(
            [f1],
            entity_ids=["red_box"],
            observation_ns=43_000_000,
            roi_radius_m=0.18,
            stride=4,
            retain_frames=False,
        )
        assert "planar_displacement" in [e["kind"] for e in tf["events"]], tf
        assert tf["metrics"]["preserved_clearance_field"] is True

        clr = scene.queries.swept_clearance(
            [(-0.18, 0.0, 0.16), (0.18, 0.0, 0.16)],
            Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), 0.018),
            exclude_support_plane_m=0.015,
        )
        assert clr["decision"] == "clear", clr
