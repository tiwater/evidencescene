"""EvidenceScene v4.4 test suite: es-dqy, es-2j2, es-d2w, and es-y0l.

Verifies over both ``SceneClient.in_process`` and live ``SceneHTTPServer`` (POSIX SHM & binary wire):
- [P0 / es-dqy]:
  1. ``track_step_fast(retain_frames=False)`` tags ``cursor_kind="ephemeral_substep"``, ``pinnable=False``
     (and ``retain_frames=True`` -> ``"full_observation"``, ``pinnable=True``); ``pin_cursor`` refuses
     ephemeral cursors; ``compute_scene_delta`` emits explicit warning + ``ephemeral_cursor_used=True``;
     ``local_roi_change`` and ``verify_relocation`` fail closed on ephemeral cursors.
  2. ``propose_drop_slots(allow_stable_stacking=True)`` labels every slot with
     ``slot_tier=("bare_surface" | "stacked_fallback")`` and strictly orders every ``bare_surface`` slot
     ahead of any ``stacked_fallback`` slot.
- [P1 / es-2j2]:
  1. Reach-aware 6-DoF grasp synthesis in ``entity_affordances`` and ``grasp_geometry``:
     - Level zero-tilt proximal grasp (``reach_mode="vertical_proximal"``) when elongated utensil extends
       inside ``r_vertical_max_m``.
     - Table-safe tilted 6-DoF approach (``reach_mode="tilted_approach"``) with jaw axis orthogonal to
       radial tilt (level fingers) on thin utensils and >= 4 cm inward wrist pullback on 6 cm objects.
     - Fail-closed ``decision="unreachable"`` when target exceeds max tilted reach OR when any tilted
       open/closed finger pad would collide with the support plane.
- [P1 / es-d2w]:
  1. Calibrated RGB-only overhead wrist frames (all-zero/missing ``depth_m`` + ``mask_hints``) project onto
     ``plane_z_m`` within <= 3 mm via ``refine_entity_xy_from_overhead_rgb`` and ``merge_region_observation``
     with strictly honest provenance (``depth_source="calibrated_rgb_ray_plane"``, ``fabricated_depth=False``,
     zero synthetic voxels written into ``ClearanceField``).
  2. Label-agnostic cross-camera 3D cavity deduplication (<= 4.5 cm) merges duplicate detections across
     cameras regardless of label while preserving distinct objects.
- [P2 / es-y0l]:
  1. ``verify_receptacle_stability`` distinguishes robot-link occlusion / one-sided 2D mask clipping
     (``decision="occluded"``, ``displacement_xyz_m=None``) from genuine rigid displacement
     (``decision="displaced"`` with accurate ``displacement_xyz_m``) and stationary envelopes
     (``decision="stable"``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric.clearance_field import Capsule3D
from evidencescene.volumetric.entity_graph import EntityMaskHint2D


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


def _render_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 280.0,
    fy: float = 280.0,
    plane_z: float = 0.0,
    mount: str = "head",
    zero_depth: bool = False,
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer returning (CalibratedRGBDFrame, {tag: bool_mask_hw})."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (178, 180, 184), dtype=np.uint8)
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
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    if zero_depth:
        depth_m = np.zeros((height, width), dtype=np.float32)
    else:
        depth_m = np.where(np.isfinite(t_best) & (t_best <= max_depth_m), t_best, 0.0).reshape(height, width).astype(np.float32)
    rgb_img = rgb.reshape(height, width, 3)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb_img,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        mount=mount,
        observation_ns=observation_ns,
    )
    return frame, masks


def _bin_boxes(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    *,
    wall_t: float = 0.016,
    rim_z: float = 0.080,
    floor_z: float = 0.0,
    tag: str = "bin",
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]]:
    col = (78, 115, 175)
    return [
        ((x0, x1, y0, y0 + wall_t, floor_z, rim_z), col, tag),
        ((x0, x1, y1 - wall_t, y1, floor_z, rim_z), col, tag),
        ((x0, x0 + wall_t, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
        ((x1 - wall_t, x1, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
    ]


def test_v44_es_dqy_ephemeral_track_step_fast_cursor_isolation() -> None:
    """es-dqy: track_step_fast(retain_frames=False) tags ephemeral_substep/pinnable=False and guards pin & diffs."""
    cube0 = ((-0.05, 0.01, -0.03, 0.03, 0.0, 0.055), (220, 55, 45), "cube")
    cube1 = ((-0.02, 0.04, -0.03, 0.03, 0.0, 0.055), (220, 55, 45), "cube")
    cube_in_bin = ((0.18, 0.24, -0.03, 0.03, 0.0, 0.055), (220, 55, 45), "cube")
    walls = _bin_boxes(0.12, 0.30, -0.09, 0.09, rim_z=0.075)

    f0, _ = _render_scene("overhead", cam_pos=(0.10, -0.35, 0.65), target=(0.10, 0.0, 0.02), boxes=[cube0, *walls], observation_ns=10_000_000)
    f1, _ = _render_scene("overhead", cam_pos=(0.10, -0.35, 0.65), target=(0.10, 0.0, 0.02), boxes=[cube1, *walls], observation_ns=43_000_000)
    f2, _ = _render_scene("overhead", cam_pos=(0.10, -0.35, 0.65), target=(0.10, 0.0, 0.02), boxes=[cube_in_bin, *walls], observation_ns=80_000_000)

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v44_dqy_ephemeral")
    try:
        r0 = scene.writer.ingest_frames([f0], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_tracking=True)
        c0 = r0["cursor"]
        scene.writer.register_receptacle("drop_bin", mode="container", bounds_xy_m=(0.12, 0.30, -0.09, 0.09), floor_z_m=0.0, rim_z_m=0.075, wall_peel_m=0.018)

        # Full observation cursor is pinnable
        pin_ok = scene.writer.pin_cursor(c0, label="pre_pick")
        assert pin_ok["pinned"] is True
        assert pin_ok["cursor_kind"] == "full_observation"
        assert pin_ok["pinnable"] is True

        # track_step_fast(retain_frames=False) -> ephemeral_substep, pinnable=False
        tf_eph = scene.writer.track_step_fast([f1], observation_ns=43_000_000, stride=4, retain_frames=False)
        assert tf_eph["cursor_kind"] == "ephemeral_substep"
        assert tf_eph["pinnable"] is False
        assert tf_eph["metrics"]["cursor_kind"] == "ephemeral_substep"
        assert tf_eph["metrics"]["pinnable"] is False
        assert tf_eph["cursor"]["revision"] > c0["revision"]

        # pin_cursor MUST refuse ephemeral_substep cursor cleanly
        pin_ref = scene.writer.pin_cursor(tf_eph["cursor"], label="bad_pin")
        assert pin_ref["pinned"] is False
        assert pin_ref["cursor_kind"] == "ephemeral_substep"
        assert pin_ref["pinnable"] is False
        assert pin_ref["reason"] == "ephemeral_substep_cursor_not_pinnable"

        # Ingest post-place full observation
        r2 = scene.writer.ingest_frames([f2], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_tracking=True)
        c2 = r2["cursor"]

        # compute_scene_delta warns explicitly when passed an ephemeral cursor
        delta_eph = scene.queries.scene_delta(tf_eph["cursor"], c2)
        assert delta_eph["ephemeral_cursor_used"] is True
        assert delta_eph["reason"] == "ephemeral_substep_cursor_warning"
        assert "before_cursor_is_ephemeral_substep" in delta_eph["warnings"]

        # local_roi_change fails closed when passed an ephemeral cursor
        roi_eph = scene.queries.local_roi_change((0.21, 0.0, 0.03), 0.05, before_cursor=tf_eph["cursor"], after_cursor=c2)
        assert roi_eph["decision"] == "unknown"
        assert roi_eph["reason"] == "ephemeral_substep_cursor_frames_not_retained"
        assert roi_eph["metrics"]["ephemeral_cursor_used"] is True

        # verify_relocation fails closed when passed an ephemeral cursor
        ver_eph = scene.queries.verify_relocation("cube", region_id="drop_bin", before_cursor=tf_eph["cursor"], at_cursor=c2)
        assert ver_eph["decision"] == "unavailable"
        assert ver_eph["reason"] == "ephemeral_substep_cursor_frames_not_retained"
        assert ver_eph["metrics"]["ephemeral_cursor_used"] is True

        # Real full observation cursors still succeed cleanly
        delta_ok = scene.queries.scene_delta(c0, c2)
        assert delta_ok["ephemeral_cursor_used"] is False
        assert delta_ok["warnings"] == []
        ver_ok = scene.queries.verify_relocation("cube", region_id="drop_bin", before_cursor=c0, at_cursor=c2)
        assert ver_ok["decision"] == "verified"

        # track_step_fast(retain_frames=True) -> full_observation, pinnable=True
        tf_full = scene.writer.track_step_fast([f2], observation_ns=110_000_000, stride=4, retain_frames=True)
        assert tf_full["cursor_kind"] == "full_observation"
        assert tf_full["pinnable"] is True
        pin_full = scene.writer.pin_cursor(tf_full["cursor"], label="retained_substep")
        assert pin_full["pinned"] is True
    finally:
        client.close()


def test_v44_es_dqy_drop_slots_slot_tier_strict_ordering() -> None:
    """es-dqy: propose_drop_slots tags slot_tier and strictly ranks every bare_surface slot ahead of stacked_fallback."""
    walls = _bin_boxes(0.08, 0.36, -0.12, 0.12, rim_z=0.080)
    # Large flat-top slab fills left ~80% while leaving room for 2 bare open floor slots on right strip
    flat_slab = ((0.10, 0.295, -0.10, 0.10, 0.0, 0.042), (185, 130, 65), "slab")
    f_mixed, _ = _render_scene("overhead", cam_pos=(0.22, 0.0, 0.80), target=(0.22, 0.0, 0.02), boxes=[*walls, flat_slab])

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v44_dqy_slot_tier")
    try:
        scene.writer.ingest_frames([f_mixed], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        scene.writer.register_receptacle("tier_bin", mode="container", bounds_xy_m=(0.08, 0.36, -0.12, 0.12), floor_z_m=0.0, rim_z_m=0.080, wall_peel_m=0.018)

        res = scene.queries.propose_drop_slots(
            "tier_bin",
            item_footprint_xy_m=(0.040, 0.040),
            max_slots=6,
            packing_mode="tight",
            allow_stable_stacking=True,
            max_stack_height_m=0.14,
        )
        assert res["decision"] == "ok"
        slots = res["slots"]
        tiers = [s["slot_tier"] for s in slots]
        assert "bare_surface" in tiers, f"Expected bare_surface slots, got {tiers}"
        assert "stacked_fallback" in tiers, f"Expected stacked_fallback slots, got {tiers}"
        first_stack = tiers.index("stacked_fallback")
        assert all(t == "bare_surface" for t in tiers[:first_stack]), f"bare_surface must strictly precede stacked_fallback: {tiers}"
        assert all(t == "stacked_fallback" for t in tiers[first_stack:]), f"stacked_fallback must follow bare_surface: {tiers}"
        assert [s["slot_index"] for s in slots] == list(range(len(slots)))
        for s in slots:
            assert (s["slot_tier"] == "stacked_fallback") == bool(s["is_stacked"])
        assert res["metrics"]["bare_surface_slot_count"] == first_stack
        assert res["metrics"]["stacked_fallback_slot_count"] == len(slots) - first_stack
    finally:
        client.close()


def test_v44_es_d2w_calibrated_rgb_only_ray_plane_and_cavity_dedup() -> None:
    """es-d2w: All-zero depth RGB-only overhead wrist cam recovers XY <= 3 mm, zero fake depth, label-agnostic dedup."""
    walls = _bin_boxes(0.14, 0.44, -0.14, 0.14, rim_z=0.080)
    # Two thin flat tiles sitting on z = 0.025 (centers at (0.24, -0.04) and (0.35, 0.05))
    true_a = (0.240, -0.040)
    true_b = (0.350, 0.050)
    tile_a = ((true_a[0] - 0.022, true_a[0] + 0.022, true_a[1] - 0.022, true_a[1] + 0.022, 0.0, 0.025), (215, 55, 50), "part_a")
    tile_b = ((true_b[0] - 0.022, true_b[0] + 0.022, true_b[1] - 0.022, true_b[1] + 0.022, 0.0, 0.025), (50, 185, 85), "part_b")

    # Overhead RGB-D view (for initial receptacle + scene setup)
    f_ov_rgbd, _ = _render_scene("overhead_rgbd", cam_pos=(0.29, 0.0, 0.82), target=(0.29, 0.0, 0.02), boxes=[*walls, tile_a], observation_ns=1_000_000)

    # TWO calibrated RGB-only wrist cameras with ALL-ZERO depth_m!
    f_wrist_1, m_w1 = _render_scene(
        "wrist_rgb_1",
        cam_pos=(0.28, -0.02, 0.42),
        target=(0.29, 0.00, 0.025),
        boxes=[*walls, tile_a, tile_b],
        mount="wrist",
        zero_depth=True,
        observation_ns=2_000_000,
    )
    f_wrist_2, m_w2 = _render_scene(
        "wrist_rgb_2",
        cam_pos=(0.31, 0.03, 0.45),
        target=(0.29, 0.00, 0.025),
        boxes=[*walls, tile_a, tile_b],
        mount="wrist",
        zero_depth=True,
        observation_ns=2_500_000,
    )
    assert float(np.max(f_wrist_1.depth_m)) == 0.0 and float(np.max(f_wrist_2.depth_m)) == 0.0

    # Grazing camera looking upward away from the plane -> must fail closed!
    f_upward, _ = _render_scene(
        "bad_cam",
        cam_pos=(0.29, 0.0, 0.40),
        target=(0.29, 0.0, 1.40),
        boxes=[],
        mount="wrist",
        zero_depth=True,
        observation_ns=3_000_000,
    )

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v44_d2w_rgb_plane")
    try:
        scene.writer.ingest_frames([f_ov_rgbd], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_clearance_field=True)
        scene.writer.register_receptacle("lab_bin", mode="container", bounds_xy_m=(0.14, 0.44, -0.14, 0.14), floor_z_m=0.0, rim_z_m=0.080, wall_peel_m=0.018)

        # 1. Pure read-only overhead RGB ray-plane projection: <= 3 mm XY accuracy & zero fabricated depth
        ref_single = scene.queries.refine_entity_xy_from_overhead_rgb(
            [f_wrist_1],
            mask_hints=[{"camera_id": "wrist_rgb_1", "mask_bool_hw": m_w1["part_a"], "entity_id_hint": "widget_red"}],
            plane_z_m=0.025,
            region_id="lab_bin",
        )
        assert ref_single["decision"] == "refined"
        assert ref_single["depth_source"] == "calibrated_rgb_ray_plane"
        assert ref_single["fabricated_depth"] is False
        err_a = math.hypot(ref_single["refined_xy_m"][0] - true_a[0], ref_single["refined_xy_m"][1] - true_a[1])
        assert err_a <= 0.003, f"Expected <= 3 mm RGB ray-plane XY accuracy, got {err_a * 1000:.2f} mm"

        # 2. Grazing / upward camera fails closed cleanly (zero depth fabrication)
        ref_bad = scene.queries.refine_entity_xy_from_overhead_rgb(
            [f_upward],
            mask_hints=[{"camera_id": "bad_cam", "mask_bool_hw": m_w1["part_a"]}],
            plane_z_m=0.025,
        )
        assert ref_bad["decision"] == "no_valid_projection"
        assert ref_bad["fabricated_depth"] is False

        # 3. Label-agnostic cross-camera 3D cavity deduplication (<= 4.5 cm) across 2 RGB-only views with DIFFERENT labels
        ref_multi = scene.queries.refine_entity_xy_from_overhead_rgb(
            [f_wrist_1, f_wrist_2],
            mask_hints=[
                {"camera_id": "wrist_rgb_1", "mask_bool_hw": m_w1["part_a"], "entity_id_hint": "label_alpha"},
                {"camera_id": "wrist_rgb_2", "mask_bool_hw": m_w2["part_a"], "entity_id_hint": "label_beta"},
                {"camera_id": "wrist_rgb_1", "mask_bool_hw": m_w1["part_b"], "entity_id_hint": "distinct_part"},
            ],
            plane_z_m=0.025,
            region_id="lab_bin",
            dedup_radius_m=0.045,
        )
        assert ref_multi["decision"] == "refined"
        assert len(ref_multi["detections"]) == 2, f"Same-position multi-cam detections must deduplicate: {ref_multi['detections']}"
        assert ref_multi["deduplicated_count"] == 1
        merged_det = [d for d in ref_multi["detections"] if len(d["observing_camera_ids"]) == 2]
        assert len(merged_det) == 1
        assert set(merged_det[0]["source_labels"]) == {"label_alpha", "label_beta"}

        # 4. merge_region_observation with RGB-only frames:
        #    - deduplicates wrist_rgb_1/wrist_rgb_2 `part_a` against EXISTING RGB-D cavity entity (`part_a`) regardless of label!
        #    - adds `part_b` honestly with depth_source="calibrated_rgb_ray_plane", voxel_count=0, fabricated_depth=False
        #    - writes ZERO fake voxels into ClearanceField (`merged_voxel_count == 0`)
        m_res = scene.writer.merge_region_observation(
            "lab_bin",
            [f_wrist_1, f_wrist_2],
            mask_hints=[
                {"camera_id": "wrist_rgb_1", "mask_bool_hw": m_w1["part_a"], "entity_id_hint": "alt_label_a"},
                {"camera_id": "wrist_rgb_2", "mask_bool_hw": m_w2["part_a"], "entity_id_hint": "other_label_a"},
                {"camera_id": "wrist_rgb_1", "mask_bool_hw": m_w1["part_b"], "entity_id_hint": "wrist_only_b"},
            ],
            plane_z_m=0.025,
            dedup_radius_m=0.045,
        )
        assert m_res["ok"] is True
        assert m_res["depth_source"] == "calibrated_rgb_ray_plane"
        assert m_res["fabricated_depth"] is False
        assert m_res["merged_voxel_count"] == 0
        assert len(m_res["interior_entity_ids"]) == 2, f"Expected 2 deduplicated cavity entities, got {m_res}"
        assert m_res["deduplicated_count"] >= 2

        states = scene.queries.entity_states()["entity_states_3d"]
        assert "wrist_only_b" in states
        assert states["wrist_only_b"]["voxel_count"] == 0
        assert states["wrist_only_b"]["metrics"]["depth_source"] == "calibrated_rgb_ray_plane"
        assert states["wrist_only_b"]["metrics"]["fabricated_depth"] is False

        # 5. RGB-only frame with NO masks fails closed cleanly (zero depth fabrication)
        m_empty = scene.writer.merge_region_observation("lab_bin", [f_wrist_1], mask_hints=())
        assert m_empty["ok"] is False
        assert m_empty["decision"] == "no_valid_observation"
        assert m_empty["fabricated_depth"] is False
    finally:
        client.close()


def test_v44_es_y0l_receptacle_robot_occlusion_vs_rigid_displacement() -> None:
    """es-y0l: Distinguish robot-link occlusion / one-sided mask clipping from genuine rigid displacement."""
    b_x0, b_x1, b_y0, b_y1 = 0.18, 0.42, -0.12, 0.12
    walls_orig = _bin_boxes(b_x0, b_x1, b_y0, b_y1, rim_z=0.080, tag="dustbin")
    floor_orig = [((b_x0 + 0.016, b_x1 - 0.016, b_y0 + 0.016, b_y1 - 0.016, 0.0, 0.004), (95, 130, 185), "dustbin")]

    cam_pos = (0.30, -0.25, 0.72)
    cam_tgt = (0.30, 0.00, 0.03)

    f_base, m_base = _render_scene("overhead", cam_pos=cam_pos, target=cam_tgt, boxes=walls_orig + floor_orig, observation_ns=1_000_000)

    # Case 2: Robot arm hovers over left side of bin (x in [0.15, 0.28], z in [0.14, 0.21]), clipping left 45% of bin mask!
    arm_box = ((0.15, 0.28, -0.14, 0.14, 0.14, 0.21), (140, 140, 145), "robot_arm")
    arm_caps = [
        Capsule3D((0.215, -0.13, 0.175), (0.215, 0.13, 0.175), 0.055),
    ]
    f_occ, m_occ = _render_scene(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=walls_orig + floor_orig + [arm_box],
        observation_ns=2_000_000,
    )

    # Case 4: Bin genuinely translated rigidly by (+0.065, +0.025, 0.0) while arm is parked harmlessly far away!
    dx_true, dy_true = 0.065, 0.025
    walls_moved = _bin_boxes(b_x0 + dx_true, b_x1 + dx_true, b_y0 + dy_true, b_y1 + dy_true, rim_z=0.080, tag="dustbin")
    floor_moved = [((b_x0 + dx_true + 0.016, b_x1 + dx_true - 0.016, b_y0 + dy_true + 0.016, b_y1 + dy_true - 0.016, 0.0, 0.004), (95, 130, 185), "dustbin")]
    parked_caps = [Capsule3D((-0.20, -0.20, 0.25), (-0.10, -0.20, 0.25), 0.04)]
    f_moved, m_moved = _render_scene(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=walls_moved + floor_moved,
        observation_ns=3_000_000,
    )

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v44_y0l_stability")
    try:
        scene.writer.ingest_frames([f_base], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        scene.writer.register_receptacle("dustbin", mode="container", bounds_xy_m=(b_x0, b_x1, b_y0, b_y1), floor_z_m=0.0, rim_z_m=0.080, wall_peel_m=0.018)

        # (a) Unoccluded stationary -> stable
        st_ok = scene.queries.verify_receptacle_stability("dustbin", mask_bool_hw=m_base["dustbin"], camera_id="overhead")
        assert st_ok["decision"] == "stable", st_ok
        assert st_ok["displacement_norm_m"] <= 0.012
        assert st_ok["robot_occluded_fraction"] == 0.0

        # (b) Robot arm occluding left half + clipped 2D bin mask -> MUST return occluded with displacement_xyz_m=None!
        scene.writer.ingest_frames([f_occ], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        st_rob = scene.queries.verify_receptacle_stability(
            "dustbin",
            robot_link_capsules_world=arm_caps,
            mask_bool_hw=m_occ["dustbin"],
            camera_id="overhead",
        )
        assert st_rob["decision"] == "occluded", st_rob
        assert st_rob["displacement_xyz_m"] is None
        assert st_rob["displacement_norm_m"] is None
        assert st_rob["robot_occluded_fraction"] >= 0.15
        assert st_rob["reobservation_hint"] is not None

        # (c) Clipped one-sided 2D mask EVEN WITHOUT robot capsules passed -> still fails closed as occluded!
        st_clip = scene.queries.verify_receptacle_stability(
            "dustbin",
            mask_bool_hw=m_occ["dustbin"],
            camera_id="overhead",
        )
        assert st_clip["decision"] == "occluded", st_clip
        assert st_clip["displacement_xyz_m"] is None

        # (d) Genuine rigid displacement (+6.5 cm X, +2.5 cm Y) -> accurately returns displaced + true vector (mask & pure RGB-D!)
        scene.writer.ingest_frames([f_moved], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        st_disp_mask = scene.queries.verify_receptacle_stability(
            "dustbin",
            robot_link_capsules_world=parked_caps,
            mask_bool_hw=m_moved["dustbin"],
            camera_id="overhead",
        )
        assert st_disp_mask["decision"] == "displaced", st_disp_mask
        assert st_disp_mask["displacement_xyz_m"] is not None
        assert abs(st_disp_mask["displacement_xyz_m"][0] - dx_true) <= 0.012
        assert abs(st_disp_mask["displacement_xyz_m"][1] - dy_true) <= 0.012

        st_disp_rgbd = scene.queries.verify_receptacle_stability(
            "dustbin",
            robot_link_capsules_world=parked_caps,
        )
        assert st_disp_rgbd["decision"] == "displaced", st_disp_rgbd
        assert abs(st_disp_rgbd["displacement_xyz_m"][0] - dx_true) <= 0.014
        assert abs(st_disp_rgbd["displacement_xyz_m"][1] - dy_true) <= 0.014
    finally:
        client.close()


def test_v44_es_2j2_reach_aware_6dof_grasp_proximal_tilted_and_unreachable() -> None:
    """es-2j2: Reach-aware proximal level grasp, table-safe tilted 6-DoF cone, and fail-closed unreachable."""
    # (a) 1.1 cm-thin radially oriented utensil centered at r=0.46 m, proximal end inside r_vertical_max_m=0.42 m
    fork_prox = ((0.390, 0.530, -0.008, 0.008, 0.0, 0.011), (195, 198, 205), "fork_prox")
    f_a, _ = _render_scene(
        "cam_a",
        cam_pos=(0.45, -0.22, 0.62),
        target=(0.46, 0.0, 0.005),
        boxes=[fork_prox],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=1_000_000,
    )

    # (b) 1.1 cm-thin radially oriented utensil strictly beyond r_vertical_max_m=0.42 m (x in [0.435, 0.545])
    fork_tilt = ((0.435, 0.545, -0.008, 0.008, 0.0, 0.011), (195, 198, 205), "fork_tilt")
    f_b, _ = _render_scene(
        "cam_b",
        cam_pos=(0.48, -0.22, 0.62),
        target=(0.49, 0.0, 0.005),
        boxes=[fork_tilt],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=2_000_000,
    )

    # (c) Compact 6 cm cube at r=0.47 m (needs >= 5 cm inward wrist pullback via tilted 6-DoF approach)
    cube_far = ((0.440, 0.500, -0.030, 0.030, 0.0, 0.060), (215, 70, 55), "cube_far")
    f_c, _ = _render_scene(
        "cam_c",
        cam_pos=(0.46, -0.26, 0.66),
        target=(0.47, 0.0, 0.030),
        boxes=[cube_far],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=3_000_000,
    )

    # (d) Far cube at r=0.65 m (strictly beyond max tilted reach 0.42 + 0.125*sin(0.55) ≈ 0.485 m)
    cube_unreach = ((0.620, 0.680, -0.030, 0.030, 0.0, 0.060), (70, 175, 95), "cube_unreach")
    f_d, _ = _render_scene(
        "cam_d",
        cam_pos=(0.64, -0.26, 0.66),
        target=(0.65, 0.0, 0.030),
        boxes=[cube_unreach],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=4_000_000,
    )

    # (e) Tangentially oriented 1.1 cm-thin utensil at r=0.47 m: tilting along narrow axis WOULD smash open finger into table!
    fork_tang = ((0.462, 0.478, -0.070, 0.070, 0.0, 0.011), (195, 198, 205), "fork_tang")
    f_e, _ = _render_scene(
        "cam_e",
        cam_pos=(0.46, -0.22, 0.62),
        target=(0.47, 0.0, 0.005),
        boxes=[fork_tang],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=5_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Proximal zero-tilt level grasp inside r_vertical_max_m
        sc_a = client.open_scene("v44_2j2_prox")
        sc_a.writer.ingest_frames([f_a], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_a = sc_a.queries.entity_affordances(
            "fork_prox",
            seed_world_xyz_m=(0.46, 0.0, 0.006),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.080,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.42,
            max_approach_tilt_rad=0.55,
            open_jaw_span_m=0.060,
            wrist_to_tcp_m=0.125,
        )
        assert aff_a["decision"] == "ready", aff_a
        p_a = aff_a["proposals"][0]
        assert p_a["reach_mode"] == "vertical_proximal", p_a
        assert math.hypot(p_a["grasp_xyz_m"][0], p_a["grasp_xyz_m"][1]) <= 0.42 + 1e-4
        assert abs(p_a["approach_axis_xyz"][2] + 1.0) <= 1e-3
        assert p_a["support_clearance_m"] is not None and p_a["support_clearance_m"] >= 0.0015
        T_a = np.asarray(p_a["grasp_pose_4x4"], dtype=np.float64)
        assert abs(float(np.linalg.det(T_a[:3, :3])) - 1.0) <= 1e-3

        # (b) Tilted 6-DoF approach on 1.1 cm utensil beyond r_vertical_max_m: jaw orthogonal to radial tilt!
        sc_b = client.open_scene("v44_2j2_thin_tilt")
        sc_b.writer.ingest_frames([f_b], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_b = sc_b.queries.entity_affordances(
            "fork_tilt",
            seed_world_xyz_m=(0.49, 0.0, 0.006),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.080,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.42,
            max_approach_tilt_rad=0.60,
            open_jaw_span_m=0.060,
            wrist_to_tcp_m=0.125,
        )
        assert aff_b["decision"] == "ready", aff_b
        p_b = aff_b["proposals"][0]
        assert p_b["reach_mode"] == "tilted_approach", p_b
        T_b = np.asarray(p_b["grasp_pose_4x4"], dtype=np.float64)
        assert abs(float(np.linalg.det(T_b[:3, :3])) - 1.0) <= 1e-3
        # Jaw axis (+X column) must stay level (Z component ~0) so neither finger smashes the table!
        assert abs(float(T_b[2, 0])) <= 0.05, f"Expected level jaw axis orthogonal to tilt, got X_z={T_b[2, 0]}"
        assert p_b["support_clearance_m"] is not None and p_b["support_clearance_m"] >= 0.0015
        assert p_b["grasp_xyz_m"][2] <= 0.0115
        g_b = np.asarray(p_b["grasp_xyz_m"], dtype=np.float64)
        z_b = np.asarray(p_b["approach_axis_xyz"], dtype=np.float64)
        wrist_b = g_b - 0.125 * z_b
        assert math.hypot(float(wrist_b[0]), float(wrist_b[1])) <= 0.42 + 1e-3

        # (c) Compact 6 cm cube at r=0.47 m: tilted 6-DoF pulls wrist inward >= 4 cm into r <= 0.42 m
        sc_c = client.open_scene("v44_2j2_cube_tilt")
        sc_c.writer.ingest_frames([f_c], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_c = sc_c.queries.entity_affordances(
            "cube_far",
            seed_world_xyz_m=(0.47, 0.0, 0.030),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.085,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.42,
            max_approach_tilt_rad=0.55,
            open_jaw_span_m=0.075,
            wrist_to_tcp_m=0.125,
        )
        assert aff_c["decision"] == "ready", aff_c
        p_c = aff_c["proposals"][0]
        assert p_c["reach_mode"] == "tilted_approach", p_c
        T_c = np.asarray(p_c["grasp_pose_4x4"], dtype=np.float64)
        assert abs(float(np.linalg.det(T_c[:3, :3])) - 1.0) <= 1e-3
        g_c = np.asarray(p_c["grasp_xyz_m"], dtype=np.float64)
        z_c = np.asarray(p_c["approach_axis_xyz"], dtype=np.float64)
        wrist_c = g_c - 0.125 * z_c
        r_g_c = math.hypot(float(g_c[0]), float(g_c[1]))
        r_w_c = math.hypot(float(wrist_c[0]), float(wrist_c[1]))
        assert r_g_c - r_w_c >= 0.040, f"Expected >= 4 cm inward wrist pullback, got {r_g_c - r_w_c:.4f} m"
        assert r_w_c <= 0.42 + 1e-3
        assert p_c["support_clearance_m"] is not None and p_c["support_clearance_m"] >= 0.015

        # (d) Far target at r=0.65 m -> fail-closed unreachable in BOTH entity_affordances & grasp_geometry
        sc_d = client.open_scene("v44_2j2_unreach")
        sc_d.writer.ingest_frames([f_d], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_d = sc_d.queries.entity_affordances(
            "cube_unreach",
            seed_world_xyz_m=(0.65, 0.0, 0.030),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.085,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.42,
            max_approach_tilt_rad=0.55,
            wrist_to_tcp_m=0.125,
        )
        assert aff_d["decision"] == "unreachable", aff_d
        assert aff_d["proposals"] == []

        gg_d = sc_d.queries.grasp_geometry(
            "cube_unreach",
            seed_world_xyz_m=(0.65, 0.0, 0.030),
            support_plane_z_m=0.0,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.42,
            max_approach_tilt_rad=0.55,
            wrist_to_tcp_m=0.125,
        )
        assert gg_d["decision"] == "unreachable", gg_d
        assert gg_d["reach_mode"] == "unreachable"

        # (e) Tangentially oriented 1.1 cm utensil at r=0.47 m: tilting along narrow axis WOULD smash table -> fail closed!
        sc_e = client.open_scene("v44_2j2_tang_unreach")
        sc_e.writer.ingest_frames([f_e], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_e = sc_e.queries.entity_affordances(
            "fork_tang",
            seed_world_xyz_m=(0.47, 0.0, 0.006),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.080,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.42,
            max_approach_tilt_rad=0.55,
            open_jaw_span_m=0.075,
            wrist_to_tcp_m=0.125,
        )
        assert aff_e["decision"] == "unreachable", aff_e
        assert aff_e["proposals"] == []
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [True, False])
def test_v44_http_daemon_and_shm_parity(use_shm: bool) -> None:
    """Full live SceneHTTPServer + POSIX SHM / binary wire parity for es-dqy, es-2j2, es-d2w, and es-y0l."""
    b_x0, b_x1, b_y0, b_y1 = 0.14, 0.40, -0.12, 0.12
    walls = _bin_boxes(b_x0, b_x1, b_y0, b_y1, rim_z=0.080, tag="bin")
    floor = [((b_x0 + 0.016, b_x1 - 0.016, b_y0 + 0.016, b_y1 - 0.016, 0.0, 0.004), (95, 130, 185), "bin")]
    slab = ((0.16, 0.34, -0.10, 0.10, 0.0, 0.042), (185, 130, 65), "slab")
    part_xy = (0.330, 0.020)
    part_box = ((part_xy[0] - 0.020, part_xy[0] + 0.020, part_xy[1] - 0.020, part_xy[1] + 0.020, 0.0, 0.025), (215, 60, 50), "part")
    arm_box = ((0.12, 0.25, -0.14, 0.14, 0.14, 0.21), (140, 140, 145), "arm")
    arm_caps = [Capsule3D((0.185, -0.12, 0.175), (0.185, 0.12, 0.175), 0.055)]
    cube_far = ((0.440, 0.500, -0.030, 0.030, 0.0, 0.060), (215, 70, 55), "cube_far")

    f_empty_bin, _ = _render_scene("overhead", cam_pos=(0.27, -0.20, 0.74), target=(0.27, 0.0, 0.02), boxes=walls + floor, observation_ns=500_000)
    f_ov, m_ov = _render_scene("overhead", cam_pos=(0.27, -0.20, 0.74), target=(0.27, 0.0, 0.02), boxes=walls + floor + [slab], observation_ns=1_000_000)
    f_occ, m_occ = _render_scene("overhead", cam_pos=(0.27, -0.20, 0.74), target=(0.27, 0.0, 0.02), boxes=walls + floor + [slab, arm_box], observation_ns=2_000_000)
    f_wr, m_wr = _render_scene("wrist_rgb", cam_pos=(0.30, 0.0, 0.42), target=(0.30, 0.0, 0.025), boxes=walls + [part_box], mount="wrist", zero_depth=True, observation_ns=3_000_000)
    f_reach, _ = _render_scene("reach_cam", cam_pos=(0.46, -0.26, 0.66), target=(0.47, 0.0, 0.030), boxes=[cube_far], observation_ns=4_000_000)

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            scene = client.open_scene(f"v44_http_{int(use_shm)}")
            scene.writer.ingest_frames([f_empty_bin], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            scene.writer.register_receptacle("bin_http", mode="container", bounds_xy_m=(b_x0, b_x1, b_y0, b_y1), floor_z_m=0.0, rim_z_m=0.080, wall_peel_m=0.018)
            r0 = scene.writer.ingest_frames([f_ov], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_tracking=True)
            c0 = r0["cursor"]

            # es-dqy over HTTP: slot_tier ordering + ephemeral cursor refusal
            slots = scene.queries.propose_drop_slots("bin_http", item_footprint_xy_m=(0.038, 0.038), max_slots=6, packing_mode="tight", allow_stable_stacking=True)
            assert slots["decision"] == "ok"
            tiers = [s["slot_tier"] for s in slots["slots"]]
            assert "bare_surface" in tiers and "stacked_fallback" in tiers
            assert tiers.index("stacked_fallback") > 0 and all(t == "stacked_fallback" for t in tiers[tiers.index("stacked_fallback"):])

            tf = scene.writer.track_step_fast([f_ov], observation_ns=1_500_000, retain_frames=False)
            assert tf["cursor_kind"] == "ephemeral_substep" and tf["pinnable"] is False
            pin_r = scene.writer.pin_cursor(tf["cursor"])
            assert pin_r["pinned"] is False and pin_r["reason"] == "ephemeral_substep_cursor_not_pinnable"

            # es-d2w over HTTP SHM/binary: RGB-only wrist frame + mask_hints
            ref = scene.queries.refine_entity_xy_from_overhead_rgb(
                [f_wr],
                mask_hints=[{"camera_id": "wrist_rgb", "mask_bool_hw": m_wr["part"], "entity_id_hint": "part_http"}],
                plane_z_m=0.025,
                region_id="bin_http",
            )
            assert ref["decision"] == "refined"
            assert ref["fabricated_depth"] is False
            assert math.hypot(ref["refined_xy_m"][0] - part_xy[0], ref["refined_xy_m"][1] - part_xy[1]) <= 0.003

            m_rgb = scene.writer.merge_region_observation(
                "bin_http",
                [f_wr],
                mask_hints=[{"camera_id": "wrist_rgb", "mask_bool_hw": m_wr["part"], "entity_id_hint": "part_http"}],
                plane_z_m=0.025,
            )
            assert m_rgb["ok"] is True and m_rgb["fabricated_depth"] is False and m_rgb["merged_voxel_count"] == 0

            # es-y0l over HTTP SHM/binary: robot occlusion vs stationary
            st0 = scene.queries.verify_receptacle_stability("bin_http", mask_bool_hw=m_ov["bin"], camera_id="overhead", at_cursor=c0)
            assert st0["decision"] == "stable"
            scene.writer.ingest_frames([f_occ], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            st_occ = scene.queries.verify_receptacle_stability(
                "bin_http",
                robot_link_capsules_world=arm_caps,
                mask_bool_hw=m_occ["bin"],
                camera_id="overhead",
            )
            assert st_occ["decision"] == "occluded" and st_occ["displacement_xyz_m"] is None

            # es-2j2 over HTTP SHM/binary: reach-aware tilted 6-DoF grasp + fail-closed unreachable
            sc_r = client.open_scene(f"v44_http_reach_{int(use_shm)}")
            sc_r.writer.ingest_frames([f_reach], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            aff_tilt = sc_r.queries.entity_affordances(
                "cube_far",
                seed_world_xyz_m=(0.47, 0.0, 0.030),
                support_plane_z_m=0.0,
                max_jaw_width_m=0.085,
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.42,
                max_approach_tilt_rad=0.55,
                open_jaw_span_m=0.075,
                wrist_to_tcp_m=0.125,
            )
            assert aff_tilt["decision"] == "ready"
            assert aff_tilt["proposals"][0]["reach_mode"] == "tilted_approach"
            assert aff_tilt["proposals"][0]["support_clearance_m"] >= 0.015

            aff_unr = sc_r.queries.entity_affordances(
                "cube_far",
                seed_world_xyz_m=(0.47, 0.0, 0.030),
                support_plane_z_m=0.0,
                max_jaw_width_m=0.085,
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.30,
                max_approach_tilt_rad=0.40,
                wrist_to_tcp_m=0.125,
            )
            assert aff_unr["decision"] == "unreachable" and aff_unr["proposals"] == []

            # es-2zy over HTTP SHM/binary: zone-tagged interior residual on flat cloth/plate with 0 bare-table residuals
            plate_box = ((0.16, 0.36, -0.10, 0.10, 0.0, 0.005), (45, 70, 120), "cloth")
            cup_box = ((0.18, 0.23, -0.03, 0.03, 0.005, 0.060), (210, 65, 55), "cup")
            eggplant_box = ((0.27, 0.33, -0.025, 0.025, 0.005, 0.020), (55, 35, 75), "eggplant")
            f_z, m_z = _render_scene(
                "overhead_z",
                cam_pos=(0.26, -0.22, 0.68),
                target=(0.26, 0.0, 0.01),
                boxes=[plate_box, cup_box, eggplant_box],
                observation_ns=5_000_000,
            )
            sc_z = client.open_scene(f"v441_http_es2zy_{int(use_shm)}")
            sc_z.writer.ingest_frames([f_z], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
            sc_z.writer.register_receptacle(
                "blue_towel",
                mode="surface",
                bounds_xy_m=(0.16, 0.36, -0.10, 0.10),
                floor_z_m=0.005,
                rim_z_m=0.005,
                support_plane_z_m=0.0,
                wall_peel_m=0.0,
            )
            sc_z.writer.ingest_frames(
                [f_z],
                clock_id="evidencescene-clock",
                observation_ns=5_100_000,
                plane_hint=PlaneHint.horizontal(0.0),
                mask_hints=[
                    EntityMaskHint2D(camera_id="overhead_z", mask_bool_hw=m_z["cup"], entity_id_hint="cup"),
                    EntityMaskHint2D(camera_id="overhead_z", mask_bool_hw=m_z["cloth"], entity_id_hint="blue_towel"),
                ],
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
            )
            st_z = sc_z.queries.entity_states()["entity_states_3d"]
            table_res = [st for st in st_z.values() if st["is_residual"] and st["support_zone"] == "table"]
            towel_res = [st for st in st_z.values() if st["is_residual"] and st["support_zone"] == "blue_towel"]
            assert len(table_res) == 0, table_res
            assert len(towel_res) == 1, towel_res
            assert "rgbd_residual_unmasked" in towel_res[0]["provenance_sources"]
            assert "overhead_z" in towel_res[0]["projected_bboxes_by_cam"]
        finally:
            client.close()


def test_v441_es_2zy_zone_tagged_residuals_flat_receptacle_and_walled_container() -> None:
    """es-2zy: Zone-tagged residual 3D foreground surfacing on table vs inside registered receptacles (plate/cloth/bin)."""
    def _box_iou(a: list[int], b: list[int]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return float(inter) / float(area_a + area_b - inter)

    # 1. Flat receptacle (blue_towel/plate, floor_z=0.005 m) with 1 masked object (`cup`) + 1 unmasked elevated (+1.5 cm) object (`eggplant`)
    towel = ((0.16, 0.36, -0.10, 0.10, 0.0, 0.005), (40, 65, 115), "blue_towel")
    cup = ((0.18, 0.23, -0.03, 0.03, 0.005, 0.060), (215, 65, 55), "cup")
    eggplant = ((0.27, 0.33, -0.025, 0.025, 0.005, 0.020), (50, 30, 70), "eggplant")  # +1.5 cm above towel!

    f_flat, m_flat = _render_scene(
        "overhead",
        cam_pos=(0.26, -0.22, 0.66),
        target=(0.26, 0.0, 0.01),
        boxes=[towel, cup, eggplant],
        width=260,
        height=200,
        fx=310.0,
        fy=310.0,
        observation_ns=1_000_000,
    )
    ys_eg, xs_eg = np.nonzero(m_flat["eggplant"])
    gt_eg_box = [int(xs_eg.min()), int(ys_eg.min()), int(xs_eg.max()), int(ys_eg.max())]

    # 2. Empty walled container (bin with 1.8 cm thick walls, rim_z=0.080 m) -> walls MUST NOT be emitted as residuals!
    b_x0, b_x1, b_y0, b_y1 = 0.16, 0.38, -0.11, 0.11
    walls = _bin_boxes(b_x0, b_x1, b_y0, b_y1, wall_t=0.018, rim_z=0.080, tag="blue_bin")
    floor = [((b_x0 + 0.018, b_x1 - 0.018, b_y0 + 0.018, b_y1 - 0.018, 0.0, 0.003), (80, 110, 160), "blue_bin")]
    f_bin_empty, m_bin_empty = _render_scene(
        "overhead",
        cam_pos=(0.27, -0.24, 0.70),
        target=(0.27, 0.0, 0.03),
        boxes=walls + floor,
        width=260,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=2_000_000,
    )

    # 3. Same walled bin WITH 1 unmasked object inside cavity + 1 unmasked object on bare table outside bin
    inner_item = ((0.24, 0.30, -0.03, 0.03, 0.003, 0.035), (220, 175, 45), "inner_item")
    table_item = ((-0.02, 0.04, -0.03, 0.03, 0.0, 0.045), (55, 195, 85), "table_item")
    f_bin_both, m_bin_both = _render_scene(
        "overhead",
        cam_pos=(0.15, -0.28, 0.74),
        target=(0.16, 0.0, 0.03),
        boxes=walls + floor + [inner_item, table_item],
        width=260,
        height=200,
        fx=280.0,
        fy=280.0,
        observation_ns=3_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # Case 1a: Flat cloth/plate with ONLY `cup` masked -> eggplant surfaced with support_zone="blue_towel", 0 table residuals
        sc1 = client.open_scene("es2zy_flat_unmasked_receptacle")
        sc1.writer.ingest_frames([f_flat], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc1.writer.register_receptacle(
            "blue_towel",
            mode="surface",
            bounds_xy_m=(0.16, 0.36, -0.10, 0.10),
            floor_z_m=0.005,
            rim_z_m=0.005,
            support_plane_z_m=0.0,
            wall_peel_m=0.0,
        )
        sc1.writer.ingest_frames(
            [f_flat],
            clock_id="evidencescene-clock",
            observation_ns=1_100_000,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_flat["cup"], entity_id_hint="cup")],
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
        )
        st1 = sc1.queries.entity_states()["entity_states_3d"]
        res_tbl_1 = [st for st in st1.values() if st["is_residual"] and st["support_zone"] == "table"]
        res_rec_1 = [st for st in st1.values() if st["is_residual"] and st["support_zone"] == "blue_towel"]
        assert len(res_tbl_1) == 0, f"Expected 0 bare-table residuals, got {res_tbl_1}"
        assert len(res_rec_1) == 1, f"Expected 1 interior residual on blue_towel, got {st1}"
        eg_st = res_rec_1[0]
        assert "rgbd_residual_unmasked" in eg_st["provenance_sources"]
        assert eg_st["metrics"]["support_zone"] == "blue_towel"
        assert "overhead" in eg_st["projected_bboxes_by_cam"]
        assert _box_iou(eg_st["projected_bboxes_by_cam"]["overhead"], gt_eg_box) >= 0.40

        # Case 1b: Flat cloth/plate with BOTH `cup` AND `blue_towel` masked -> towel mask MUST NOT erase elevated eggplant!
        sc1b = client.open_scene("es2zy_flat_masked_receptacle")
        sc1b.writer.ingest_frames([f_flat], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc1b.writer.register_receptacle(
            "blue_towel",
            mode="surface",
            bounds_xy_m=(0.16, 0.36, -0.10, 0.10),
            floor_z_m=0.005,
            rim_z_m=0.005,
            support_plane_z_m=0.0,
            wall_peel_m=0.0,
        )
        sc1b.writer.ingest_frames(
            [f_flat],
            clock_id="evidencescene-clock",
            observation_ns=1_200_000,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_flat["cup"], entity_id_hint="cup"),
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_flat["blue_towel"], entity_id_hint="blue_towel"),
            ],
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
        )
        st1b = sc1b.queries.entity_states()["entity_states_3d"]
        assert [st for st in st1b.values() if st["is_residual"] and st["support_zone"] == "table"] == []
        res_rec_1b = [st for st in st1b.values() if st["is_residual"] and st["support_zone"] == "blue_towel"]
        assert len(res_rec_1b) == 1, st1b
        assert _box_iou(res_rec_1b[0]["projected_bboxes_by_cam"]["overhead"], gt_eg_box) >= 0.40

        # Case 2: Empty walled container -> container walls (within wall_peel_m) are NEVER emitted as residuals!
        sc2 = client.open_scene("es2zy_empty_walled_bin")
        sc2.writer.ingest_frames([f_bin_empty], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc2.writer.register_receptacle(
            "blue_bin",
            mode="container",
            bounds_xy_m=(b_x0, b_x1, b_y0, b_y1),
            floor_z_m=0.003,
            rim_z_m=0.080,
            support_plane_z_m=0.0,
            wall_peel_m=0.022,
        )
        sc2.writer.ingest_frames(
            [f_bin_empty],
            clock_id="evidencescene-clock",
            observation_ns=2_100_000,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_bin_empty["blue_bin"], entity_id_hint="blue_bin")],
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
        )
        st2 = sc2.queries.entity_states()["entity_states_3d"]
        all_res_2 = [st for st in st2.values() if st["is_residual"]]
        assert len(all_res_2) == 0, f"Container walls must NEVER be emitted as residuals, got {all_res_2}"

        # Case 3: Walled bin (masked) containing 1 unmasked interior item + 1 unmasked tabletop item -> both zones tagged cleanly!
        sc3 = client.open_scene("es2zy_bin_and_table_residuals")
        sc3.writer.ingest_frames([f_bin_both], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc3.writer.register_receptacle(
            "blue_bin",
            mode="container",
            bounds_xy_m=(b_x0, b_x1, b_y0, b_y1),
            floor_z_m=0.003,
            rim_z_m=0.080,
            support_plane_z_m=0.0,
            wall_peel_m=0.022,
        )
        sc3.writer.ingest_frames(
            [f_bin_both],
            clock_id="evidencescene-clock",
            observation_ns=3_100_000,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_bin_both["blue_bin"], entity_id_hint="blue_bin")],
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
        )
        st3 = sc3.queries.entity_states()["entity_states_3d"]
        res_tbl_3 = [st for st in st3.values() if st["is_residual"] and st["support_zone"] == "table"]
        res_bin_3 = [st for st in st3.values() if st["is_residual"] and st["support_zone"] == "blue_bin"]
        assert len(res_tbl_3) == 1, f"Expected 1 bare-table residual, got {res_tbl_3}"
        assert len(res_bin_3) == 1, f"Expected 1 interior bin residual (and 0 wall residuals), got {res_bin_3}"
        assert "overhead" in res_tbl_3[0]["projected_bboxes_by_cam"]
        assert "overhead" in res_bin_3[0]["projected_bboxes_by_cam"]
    finally:
        client.close()


def test_v441_ephemeral_cursor_affordance_skew_and_unreachable_precedence() -> None:
    """v4.4.1 hardening: no OBB-vs-depth skew when at_cursor=None after ephemeral track_step_fast, and unreachable > jaw-overflow when item fits jaw."""
    # Exact SIRA live sequence: 4 cm cube at x=0.55 -> track_step_fast(retain_frames=False) shifts cube to x=0.57, y=0.01
    box_t0 = ((0.53, 0.57, -0.02, 0.02, 0.0, 0.04), (210, 65, 50), "obj_0")
    box_t1 = ((0.55, 0.59, -0.01, 0.03, 0.0, 0.04), (210, 65, 50), "obj_0")
    oversized = ((0.20, 0.32, -0.06, 0.06, 0.0, 0.06), (60, 140, 210), "wide_box")

    f1, _ = _render_scene("cam", cam_pos=(0.56, -0.24, 0.65), target=(0.56, 0.0, 0.02), boxes=[box_t0], observation_ns=1_000_000)
    f2, _ = _render_scene("cam", cam_pos=(0.56, -0.24, 0.65), target=(0.56, 0.0, 0.02), boxes=[box_t1], observation_ns=2_000_000)
    f_wide, _ = _render_scene("cam", cam_pos=(0.26, -0.24, 0.65), target=(0.26, 0.0, 0.03), boxes=[oversized], observation_ns=3_000_000)

    client = SceneClient.in_process(SceneService())
    try:
        scene = client.open_scene("v441_ephem_skew")
        r1 = scene.writer.ingest_frames([f1], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_tracking=True)
        full_cur = r1["cursor"]
        eids = list(scene.queries.entity_states()["entity_states_3d"].keys())
        assert len(eids) >= 1
        eid = eids[0]

        tf = scene.writer.track_step_fast([f2], observation_ns=2_000_000, retain_frames=False)
        assert tf["cursor_kind"] == "ephemeral_substep" and tf["pinnable"] is False

        # 1. at_cursor=None (latest head is ephemeral!) -> steps back consistently to full_cur (NO OBB-vs-depth skew!)
        aff_default = scene.queries.entity_affordances(eid, max_jaw_width_m=0.08)
        assert aff_default["decision"] == "ready", aff_default
        assert aff_default["scene_cursor"]["revision"] == full_cur["revision"]
        assert aff_default["metrics"].get("resolved_from_ephemeral_cursor") is True

        # 2. Same call with unreachable vertical envelope (r_vertical_max_m=0.12, max_approach_tilt_rad=0.0) -> unreachable (NEVER insufficient_grasp_geometry!)
        aff_unr = scene.queries.entity_affordances(
            eid,
            max_jaw_width_m=0.08,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.12,
            max_approach_tilt_rad=0.0,
        )
        assert aff_unr["decision"] == "unreachable", aff_unr
        assert aff_unr["proposals"] == []
        assert aff_unr["metrics"].get("resolved_from_ephemeral_cursor") is True

        # 3. grasp_geometry with at_cursor=None also steps back consistently to full_cur
        gg_default = scene.queries.grasp_geometry(eid)
        assert gg_default["decision"] == "ready", gg_default
        assert gg_default["scene_cursor"]["revision"] == full_cur["revision"]
        assert gg_default["metrics"].get("resolved_from_ephemeral_cursor") is True

        # 4. True oversized 12 cm box with max_jaw_width_m=0.08 STILL honestly reports insufficient_grasp_geometry!
        sc_w = client.open_scene("v441_oversized")
        sc_w.writer.ingest_frames([f_wide], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_w = sc_w.queries.entity_affordances(
            "wide_box",
            seed_world_xyz_m=(0.26, 0.0, 0.03),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.08,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.12,
            max_approach_tilt_rad=0.0,
        )
        assert aff_w["decision"] == "insufficient_grasp_geometry", aff_w
        assert aff_w["ungraspable_exceeds_jaw_width"] is True
    finally:
        client.close()
