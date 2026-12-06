"""M2 (Pillar 1) adversarial & latency verification suite for EvidenceScene v4.0.0a2.

Covers:
1. Mask-free cluttered tabletop (6 objects, rotated OBB accuracy, single-revision atomic commit).
2. Nested concave container (`contained_in` + `supported_by`, both mask-free interior split &
   mask-assisted, plus `placed_in` / `removed_from` SceneStateDiff transitions).
3. Adjacent / touching objects (`adjacent_contact` edges, mask-assisted 0 mm gap splitting,
   multi-view mask fusion, `translated_and_rotated` accuracy).
4. Mandatory occlusion honesty: foreground occlusion, out-of-FOV, robot `exclude_mask`, and
   multi-view conflict MUST emit `occluded_unknown` (NEVER `disappeared_observed_free`);
   genuine observed-free removal emits `disappeared_observed_free`.
5. Stacked support (`placed_on`), airborne (`lifted`), and newly introduced (`appeared`) deltas.
6. Latency receipts: CPU p50 <= 6.0 ms entity graph update and p50 <= 0.8 ms `compute_scene_delta`.
"""

from __future__ import annotations

import math
import os

import numpy as np


def _latency_budget_scale() -> float:
    raw = os.environ.get("EVIDENCESCENE_BUDGET_SCALE")
    if raw:
        return max(1.0, float(raw))
    in_ci = os.environ.get("CI", "").lower() in ("1", "true", "yes") or os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if not in_ci:
        return 1.0
    return 4.5 if os.environ.get("EVIDENCESCENE_DISABLE_NATIVE") == "1" else 3.5
import pytest

from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import RevisionConflict
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    EntityMaskHint2D,
    build_volumetric_entity_graph,
    compute_scene_delta,
)


def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    """Build 4x4 OpenCV world_from_camera (+Z forward toward target, +Y image down, +X image right)."""
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, world_up))) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _render_opencv_rgbd(
    camera_id: str,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    boxes: list[dict] = (),
    hollow_boxes: list[dict] = (),
    width: int = 128,
    height: int = 128,
    fx: float = 175.0,
    table_z: float = 0.0,
    exclude_mask: np.ndarray | None = None,
) -> tuple[RGBDFrameInput, dict[str, np.ndarray]]:
    """Fast vectorized analytic ray-caster for oriented/axis-aligned boxes & concave containers.

    Returns ``(RGBDFrameInput, label_masks_by_name)`` where each box/hollow_box dict supports:
      - ``name``: optional mask label name
      - ``center``: (cx, cy, cz)
      - ``extents``: (dx, dy, dz)
      - ``yaw_deg``: optional Z rotation in degrees (default 0)
      - ``color``: (r, g, b) uint8
      - ``wall_m`` / ``floor_m``: for hollow_boxes (open-top concave container!)
    """
    cx_p, cy_p = width * 0.5, height * 0.5
    K = np.array([[fx, 0.0, cx_p], [0.0, fx, cy_p], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv(cam_pos, target)
    R_wc = T_wc[:3, :3]
    origin = T_wc[:3, 3]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays_c = np.stack([(us - cx_p) / fx, (vs - cy_p) / fx, np.ones_like(us)], axis=-1)  # (H, W, 3)
    rays_w = rays_c @ R_wc.T  # Note: ray parameter t equals OpenCV depth Z!

    # Start with tabletop plane z = table_z
    rz = rays_w[..., 2]
    t_best = np.where(rz < -1e-6, (table_z - origin[2]) / np.where(rz < -1e-6, rz, -1.0), 3.0)
    t_best = np.where((t_best > 0.05) & (t_best < 3.5), t_best, 3.0)
    rgb = np.full((height, width, 3), 170, dtype=np.uint8)
    label_id = np.full((height, width), -1, dtype=np.int32)
    names: list[str] = []

    def _intersect_obb(center, extents, yaw_deg: float, color, lbl_idx: int) -> None:
        nonlocal t_best
        c = np.asarray(center, dtype=np.float64)
        half = 0.5 * np.asarray(extents, dtype=np.float64)
        th = math.radians(float(yaw_deg))
        ct, st = math.cos(th), math.sin(th)
        R_box = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Transform rays into box local frame
        o_loc = (origin - c) @ R_box
        d_loc = rays_w @ R_box
        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), 1e9)
        t0 = (-half - o_loc) * inv_d
        t1 = (half - o_loc) * inv_d
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best) & (tmin > 0.05)
        if np.any(hit):
            t_best[hit] = tmin[hit]
            rgb[hit] = np.asarray(color, dtype=np.uint8)
            label_id[hit] = lbl_idx

    for b in boxes:
        idx = len(names)
        names.append(str(b.get("name", f"box_{idx}")))
        _intersect_obb(b["center"], b["extents"], b.get("yaw_deg", 0.0), b["color"], idx)

    for hb in hollow_boxes:
        idx = len(names)
        names.append(str(hb.get("name", f"container_{idx}")))
        cx, cy, cz = hb["center"]
        dx, dy, dz = hb["extents"]
        wall = float(hb.get("wall_m", 0.014))
        floor_h = float(hb.get("floor_m", 0.012))
        col = hb["color"]
        z0 = cz - 0.5 * dz
        # Floor + 4 perimeter walls (all sharing same container label!)
        _intersect_obb((cx, cy, z0 + 0.5 * floor_h), (dx, dy, floor_h), 0.0, col, idx)
        _intersect_obb((cx - 0.5 * dx + 0.5 * wall, cy, cz), (wall, dy, dz), 0.0, col, idx)
        _intersect_obb((cx + 0.5 * dx - 0.5 * wall, cy, cz), (wall, dy, dz), 0.0, col, idx)
        _intersect_obb((cx, cy - 0.5 * dy + 0.5 * wall, cz), (dx, wall, dz), 0.0, col, idx)
        _intersect_obb((cx, cy + 0.5 * dy - 0.5 * wall, cz), (dx, wall, dz), 0.0, col, idx)

    masks = {name: (label_id == i) for i, name in enumerate(names)}
    frame = RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=t_best.astype(np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        exclude_mask=exclude_mask,
    )
    return frame, masks


def test_mask_free_cluttered_tabletop_obb_accuracy_and_single_revision_commit() -> None:
    """Cluttered 6-object tabletop in mask-free mode: accurate OBBs, support edges, single revision+1."""
    scene_boxes = [
        {"name": "rot_box", "center": (-0.18, -0.10, 0.04), "extents": (0.11, 0.055, 0.08), "yaw_deg": 35.0, "color": (210, 60, 50)},
        {"name": "tall_box", "center": (0.16, -0.10, 0.06), "extents": (0.055, 0.055, 0.12), "yaw_deg": 0.0, "color": (50, 195, 70)},
        {"name": "flat_slab", "center": (0.0, -0.12, 0.02), "extents": (0.08, 0.07, 0.04), "yaw_deg": 0.0, "color": (60, 100, 220)},
        {"name": "cube_nw", "center": (-0.16, 0.11, 0.035), "extents": (0.06, 0.06, 0.07), "yaw_deg": 0.0, "color": (220, 185, 45)},
        {"name": "cube_n", "center": (0.0, 0.12, 0.045), "extents": (0.065, 0.055, 0.09), "yaw_deg": 0.0, "color": (190, 60, 200)},
        {"name": "cube_ne", "center": (0.17, 0.11, 0.035), "extents": (0.06, 0.06, 0.07), "yaw_deg": 0.0, "color": (50, 200, 200)},
    ]
    f0, _ = _render_opencv_rgbd("cam0", (0.0, -0.35, 0.65), (0.0, 0.0, 0.03), boxes=scene_boxes)
    f1, _ = _render_opencv_rgbd("cam1", (0.0, 0.35, 0.65), (0.0, 0.0, 0.03), boxes=scene_boxes)

    rt = EvidenceSceneRuntime("world", voxel_size_m=0.008)
    c0 = rt.snapshot().cursor
    out = rt.ingest_frames(
        [f0, f1],
        clock_id="sim-clk",
        observation_ns=1_000_000,
        stride=2,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        enable_entity_graph=True,
    )
    snap = rt.snapshot()
    # Single atomic revision+1 commit for surface + poses + ALL 6 volumetric entity states + relation edges!
    assert snap.cursor.revision == c0.revision + 1
    assert out["volumetric_graph"]["mode"] == "mask_free"
    assert len(snap.entity_states_3d) == 6
    assert all(st.supported_by == ("plane:0",) for st in snap.entity_states_3d.values())

    # Verify rotated box OBB centroid, extents, and 35-deg orientation accuracy
    rot_st = min(
        snap.entity_states_3d.values(),
        key=lambda st: math.dist(st.obb.center_xyz_m[:2], (-0.18, -0.10)),
    )
    assert math.dist(rot_st.obb.center_xyz_m, (-0.18, -0.10, 0.04)) <= 0.012
    assert abs(rot_st.obb.extents_xyz_m[0] - 0.11) <= 0.014
    assert abs(rot_st.obb.extents_xyz_m[1] - 0.055) <= 0.014
    R = rot_st.obb.rotation_matrix()
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-6
    yaw_est = math.degrees(math.atan2(R[1, 0], R[0, 0])) % 180.0
    assert min(abs(yaw_est - 35.0), abs(yaw_est - 145.0)) <= 6.0

    # Verify changes_since() replays all entity_state_3d + relation_edges cleanly under rev 1
    batch = rt.store.changes_since(c0)
    assert not batch.resnapshot_required
    assert all(ch.cursor == snap.cursor for ch in batch.changes)
    assert sum(1 for ch in batch.changes if ch.kind == "entity_state_3d") == 6
    assert any(ch.kind == "relation_edges" for ch in batch.changes)


def test_nested_container_containment_and_placed_in_removed_from_deltas() -> None:
    """Nested container (bowl/box + interior cube): mask-free split + mask-assisted placed_in/removed_from."""
    bowl = {"name": "bowl", "center": (0.0, 0.0, 0.04), "extents": (0.18, 0.18, 0.08), "wall_m": 0.016, "floor_m": 0.012, "color": (210, 210, 220)}
    cube_in = {"name": "cube", "center": (0.0, 0.0, 0.042), "extents": (0.05, 0.05, 0.06), "color": (220, 50, 50)}
    cube_out = {"name": "cube", "center": (0.20, 0.0, 0.03), "extents": (0.05, 0.05, 0.06), "color": (220, 50, 50)}

    # Part A: Mask-free concave container interior splitting detects BOTH bowl & interior cube!
    f_free, _ = _render_opencv_rgbd("top", (0.0, -0.02, 0.62), (0.0, 0.0, 0.03), boxes=[cube_in], hollow_boxes=[bowl])
    rt_free = EvidenceSceneRuntime("world")
    rt_free.ingest_frames(
        [f_free],
        clock_id="sim-clk",
        observation_ns=100,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        enable_entity_graph=True,
    )
    st_free = rt_free.snapshot().entity_states_3d
    assert len(st_free) == 2, f"Expected mask-free cavity split into bowl + cube, got {list(st_free.keys())}"
    inner = min(st_free.values(), key=lambda s: s.obb.xy_area_m2())
    outer = max(st_free.values(), key=lambda s: s.obb.xy_area_m2())
    assert outer.entity_id in inner.contained_in
    assert outer.entity_id in inner.supported_by

    # Part B: Mask-assisted full pre -> placed_in -> removed_from delta lifecycle
    rt = EvidenceSceneRuntime("world")
    f0, m0 = _render_opencv_rgbd("top", (0.05, -0.05, 0.65), (0.05, 0.0, 0.03), boxes=[cube_out], hollow_boxes=[bowl])
    s0 = rt.ingest_frames(
        [f0],
        clock_id="sim-clk",
        observation_ns=100,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("top", mask_bool_hw=m0["bowl"], entity_id_hint="bowl", source_id="sam3"),
            EntityMaskHint2D("top", mask_bool_hw=m0["cube"], entity_id_hint="cube", source_id="sam3"),
        ],
    )
    assert rt.snapshot().entity_states_3d["cube"].contained_in == ()
    assert rt.snapshot().entity_states_3d["cube"].supported_by == ("plane:0",)

    f1, m1 = _render_opencv_rgbd("top", (0.05, -0.05, 0.65), (0.05, 0.0, 0.03), boxes=[cube_in], hollow_boxes=[bowl])
    s1 = rt.ingest_frames(
        [f1],
        clock_id="sim-clk",
        observation_ns=200,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("top", mask_bool_hw=m1["bowl"], entity_id_hint="bowl", source_id="sam3"),
            EntityMaskHint2D("top", mask_bool_hw=m1["cube"], entity_id_hint="cube", source_id="sam3"),
        ],
    )
    diff_in = rt.compute_scene_delta(s0["cursor"], s1["cursor"])
    assert diff_in.entity_deltas["cube"].delta_class == "placed_in"
    assert diff_in.entity_deltas["cube"].containment_added == ("bowl",)
    assert diff_in.entity_deltas["cube"].support_added == ("bowl",)
    assert diff_in.entity_deltas["cube"].support_removed == ("plane:0",)
    assert any(e.subject_id == "cube" and e.object_id == "bowl" for e in diff_in.containment_edges_added)
    assert diff_in.entity_deltas["bowl"].delta_class == "stationary"

    # Remove cube from bowl back to tabletop -> `removed_from`
    f2, m2 = _render_opencv_rgbd("top", (0.05, -0.05, 0.65), (0.05, 0.0, 0.03), boxes=[cube_out], hollow_boxes=[bowl])
    s2 = rt.ingest_frames(
        [f2],
        clock_id="sim-clk",
        observation_ns=300,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("top", mask_bool_hw=m2["bowl"], entity_id_hint="bowl", source_id="sam3"),
            EntityMaskHint2D("top", mask_bool_hw=m2["cube"], entity_id_hint="cube", source_id="sam3"),
        ],
    )
    diff_out = rt.compute_scene_delta(s1["cursor"], s2["cursor"])
    assert diff_out.entity_deltas["cube"].delta_class == "removed_from"
    assert diff_out.entity_deltas["cube"].containment_removed == ("bowl",)
    assert any(e.subject_id == "cube" and e.object_id == "bowl" for e in diff_out.containment_edges_removed)


def test_adjacent_contact_and_mask_assisted_touching_split() -> None:
    """Zero-gap touching blocks split via multi-view masks + `adjacent_contact` + `translated_and_rotated`."""
    boxes0 = [
        {"name": "block_a", "center": (-0.04, 0.0, 0.035), "extents": (0.08, 0.06, 0.07), "yaw_deg": 0.0, "color": (210, 60, 50)},
        {"name": "block_b", "center": (0.04, 0.0, 0.035), "extents": (0.08, 0.045, 0.07), "yaw_deg": 0.0, "color": (45, 190, 75)},
        {"name": "block_far", "center": (0.0, 0.20, 0.035), "extents": (0.06, 0.06, 0.07), "yaw_deg": 0.0, "color": (55, 95, 220)},
    ]
    f0a, m0a = _render_opencv_rgbd("c0", (-0.15, -0.32, 0.62), (0.0, 0.05, 0.03), boxes=boxes0)
    f0b, m0b = _render_opencv_rgbd("c1", (0.15, -0.32, 0.62), (0.0, 0.05, 0.03), boxes=boxes0)

    rt = EvidenceSceneRuntime("world")
    s0 = rt.ingest_frames(
        [f0a, f0b],
        clock_id="sim-clk",
        observation_ns=100,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=m0a["block_a"], entity_id_hint="block_a", source_id="gdino"),
            EntityMaskHint2D("c1", mask_bool_hw=m0b["block_a"], entity_id_hint="block_a", source_id="gdino"),
            EntityMaskHint2D("c0", mask_bool_hw=m0a["block_b"], entity_id_hint="block_b", source_id="gdino"),
            EntityMaskHint2D("c1", mask_bool_hw=m0b["block_b"], entity_id_hint="block_b", source_id="gdino"),
            EntityMaskHint2D("c0", mask_bool_hw=m0a["block_far"], entity_id_hint="block_far", source_id="gdino"),
        ],
    )
    snap0 = rt.snapshot()
    assert set(snap0.entity_states_3d.keys()) == {"block_a", "block_b", "block_far"}
    # Multi-view fusion merged c0 + c1 masks for block_a & block_b
    assert set(snap0.entity_states_3d["block_a"].observing_camera_ids) == {"c0", "c1"}
    adj_pairs = {
        frozenset((e.subject_id, e.object_id))
        for e in snap0.relation_edges
        if e.relation == "adjacent_contact"
    }
    assert frozenset(("block_a", "block_b")) in adj_pairs
    assert frozenset(("block_a", "block_far")) not in adj_pairs

    # Translate + rotate block_b by +9 cm and +35 deg while block_a & block_far stay stationary
    boxes1 = [
        boxes0[0],
        {"name": "block_b", "center": (0.13, 0.0, 0.035), "extents": (0.08, 0.045, 0.07), "yaw_deg": 35.0, "color": (45, 190, 75)},
        boxes0[2],
    ]
    f1a, m1a = _render_opencv_rgbd("c0", (-0.15, -0.32, 0.62), (0.0, 0.05, 0.03), boxes=boxes1)
    f1b, m1b = _render_opencv_rgbd("c1", (0.15, -0.32, 0.62), (0.0, 0.05, 0.03), boxes=boxes1)
    s1 = rt.ingest_frames(
        [f1a, f1b],
        clock_id="sim-clk",
        observation_ns=200,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=m1a["block_a"], entity_id_hint="block_a"),
            EntityMaskHint2D("c1", mask_bool_hw=m1b["block_a"], entity_id_hint="block_a"),
            EntityMaskHint2D("c0", mask_bool_hw=m1a["block_b"], entity_id_hint="block_b"),
            EntityMaskHint2D("c1", mask_bool_hw=m1b["block_b"], entity_id_hint="block_b"),
            EntityMaskHint2D("c0", mask_bool_hw=m1a["block_far"], entity_id_hint="block_far"),
        ],
    )
    diff = rt.compute_scene_delta(s0["cursor"], s1["cursor"])
    db = diff.entity_deltas["block_b"]
    assert db.delta_class == "translated_and_rotated", db
    assert db.translation_norm_m is not None and abs(db.translation_norm_m - 0.09) <= 0.015
    assert db.rotation_angle_deg is not None and abs(db.rotation_angle_deg - 35.0) <= 8.0
    assert diff.entity_deltas["block_a"].delta_class == "stationary"
    assert diff.entity_deltas["block_far"].delta_class == "stationary"


def test_mandatory_occlusion_honesty_never_false_disappeared() -> None:
    """Foreground occlusion, out-of-FOV, exclude_mask, and multi-view conflict MUST emit `occluded_unknown`."""
    red = {"name": "red", "center": (-0.10, 0.0, 0.04), "extents": (0.07, 0.07, 0.08), "color": (215, 55, 50)}
    blue = {"name": "blue", "center": (0.12, 0.0, 0.04), "extents": (0.07, 0.07, 0.08), "color": (50, 90, 220)}
    cam_pos = (0.0, -0.40, 0.55)
    cam_tgt = (0.0, 0.0, 0.04)

    rt = EvidenceSceneRuntime("world")
    f0, m0 = _render_opencv_rgbd("head", cam_pos, cam_tgt, boxes=[red, blue])
    s0 = rt.ingest_frames(
        [f0],
        clock_id="sim-clk",
        observation_ns=100,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("head", mask_bool_hw=m0["red"], entity_id_hint="red"),
            EntityMaskHint2D("head", mask_bool_hw=m0["blue"], entity_id_hint="blue"),
        ],
    )

    # 1. Foreground occluder blocks `red` completely -> MUST emit `occluded_unknown`, NEVER disappeared!
    occluder = {"name": "arm", "center": (-0.06, -0.18, 0.24), "extents": (0.20, 0.05, 0.22), "color": (85, 85, 90)}
    f_occ, m_occ = _render_opencv_rgbd("head", cam_pos, cam_tgt, boxes=[red, blue, occluder])
    s_occ = rt.ingest_frames(
        [f_occ],
        clock_id="sim-clk",
        observation_ns=200,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[EntityMaskHint2D("head", mask_bool_hw=m_occ["blue"], entity_id_hint="blue")],
    )
    diff_occ = rt.compute_scene_delta(s0["cursor"], s_occ["cursor"])
    assert diff_occ.entity_deltas["red"].delta_class == "occluded_unknown", diff_occ.entity_deltas["red"]
    assert "red" in diff_occ.unobserved_entity_ids
    assert diff_occ.entity_deltas["blue"].delta_class == "stationary"

    # 2. Camera pans away (`red` out of FOV) -> MUST emit `occluded_unknown` (`out_of_fov`)!
    f_oof, _ = _render_opencv_rgbd("head", (2.0, -0.40, 0.55), (2.0, 0.0, 0.04), boxes=[])
    s_oof = rt.ingest_frames(
        [f_oof],
        clock_id="sim-clk",
        observation_ns=300,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        enable_entity_graph=True,
    )
    diff_oof = rt.compute_scene_delta(s0["cursor"], s_oof["cursor"])
    assert diff_oof.entity_deltas["red"].delta_class == "occluded_unknown"
    assert diff_oof.entity_deltas["red"].after_visibility == "out_of_fov"

    # 3. Robot `exclude_mask` covers `red` -> MUST emit `occluded_unknown`!
    f_mask, m_mask = _render_opencv_rgbd("head", cam_pos, cam_tgt, boxes=[red, blue], exclude_mask=m0["red"])
    s_mask = rt.ingest_frames(
        [f_mask],
        clock_id="sim-clk",
        observation_ns=400,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[EntityMaskHint2D("head", mask_bool_hw=m_mask["blue"], entity_id_hint="blue")],
    )
    diff_mask = rt.compute_scene_delta(s0["cursor"], s_mask["cursor"])
    assert diff_mask.entity_deltas["red"].delta_class == "occluded_unknown"

    # 4. Multi-view conflict: cam0 sees empty tabletop at `red`, cam1 sees occluder blocking `red` -> `occluded_unknown`!
    occluder_c1 = {"name": "arm_c1", "center": (-0.175, -0.175, 0.29), "extents": (0.18, 0.06, 0.22), "color": (85, 85, 90)}
    f_c0_empty, m_c0_e = _render_opencv_rgbd("c0", cam_pos, cam_tgt, boxes=[blue])
    f_c1_occ, m_c1_o = _render_opencv_rgbd("c1", (-0.25, -0.35, 0.55), cam_tgt, boxes=[blue, occluder_c1])
    s_conf = rt.ingest_frames(
        [f_c0_empty, f_c1_occ],
        clock_id="sim-clk",
        observation_ns=500,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[EntityMaskHint2D("c0", mask_bool_hw=m_c0_e["blue"], entity_id_hint="blue")],
    )
    diff_conf = rt.compute_scene_delta(s0["cursor"], s_conf["cursor"])
    assert diff_conf.entity_deltas["red"].delta_class == "occluded_unknown"

    # 5. Genuine removal: clear tabletop observed where `red` stood -> `disappeared_observed_free`!
    f_gone, m_gone = _render_opencv_rgbd("head", cam_pos, cam_tgt, boxes=[blue])
    s_gone = rt.ingest_frames(
        [f_gone],
        clock_id="sim-clk",
        observation_ns=600,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[EntityMaskHint2D("head", mask_bool_hw=m_gone["blue"], entity_id_hint="blue")],
    )
    diff_gone = rt.compute_scene_delta(s0["cursor"], s_gone["cursor"])
    assert diff_gone.entity_deltas["red"].delta_class == "disappeared_observed_free", diff_gone.entity_deltas["red"]
    assert "red" in diff_gone.changed_entity_ids

    # Cross-epoch reset raises RevisionConflict cleanly
    rt.reset()
    with pytest.raises(RevisionConflict):
        rt.compute_scene_delta(s0["cursor"])


def test_stacked_support_lifted_and_appeared_deltas() -> None:
    """Verify `placed_on` (stacking), `lifted` (airborne), and `appeared` (new entity) deltas."""
    base = {"name": "base", "center": (0.0, 0.0, 0.03), "extents": (0.12, 0.12, 0.06), "color": (90, 95, 195)}
    top_tbl = {"name": "top_blk", "center": (0.18, 0.0, 0.025), "extents": (0.06, 0.06, 0.05), "color": (215, 65, 55)}
    top_on = {"name": "top_blk", "center": (0.0, 0.0, 0.085), "extents": (0.06, 0.06, 0.05), "color": (215, 65, 55)}
    top_air = {"name": "top_blk", "center": (0.18, 0.0, 0.18), "extents": (0.06, 0.06, 0.05), "color": (215, 65, 55)}
    new_blk = {"name": "new_blk", "center": (-0.18, 0.0, 0.03), "extents": (0.06, 0.06, 0.06), "color": (55, 200, 75)}

    cam = (0.0, -0.42, 0.62)
    tgt = (0.0, 0.0, 0.04)
    rt = EvidenceSceneRuntime("world")

    f0, m0 = _render_opencv_rgbd("c0", cam, tgt, boxes=[base, top_tbl])
    s0 = rt.ingest_frames(
        [f0], clock_id="clk", observation_ns=100, stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=m0["base"], entity_id_hint="base"),
            EntityMaskHint2D("c0", mask_bool_hw=m0["top_blk"], entity_id_hint="top_blk"),
        ],
    )

    f1, m1 = _render_opencv_rgbd("c0", cam, tgt, boxes=[base, top_on, new_blk])
    s1 = rt.ingest_frames(
        [f1], clock_id="clk", observation_ns=200, stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=m1["base"], entity_id_hint="base"),
            EntityMaskHint2D("c0", mask_bool_hw=m1["top_blk"], entity_id_hint="top_blk"),
            EntityMaskHint2D("c0", mask_bool_hw=m1["new_blk"], entity_id_hint="new_blk"),
        ],
    )
    d01 = rt.compute_scene_delta(s0["cursor"], s1["cursor"])
    assert d01.entity_deltas["top_blk"].delta_class == "placed_on", d01.entity_deltas["top_blk"]
    assert d01.entity_deltas["top_blk"].support_added == ("base",)
    assert d01.entity_deltas["new_blk"].delta_class == "appeared"

    f2, m2 = _render_opencv_rgbd("c0", cam, tgt, boxes=[base, top_air, new_blk])
    s2 = rt.ingest_frames(
        [f2], clock_id="clk", observation_ns=300, stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=m2["base"], entity_id_hint="base"),
            EntityMaskHint2D("c0", mask_bool_hw=m2["top_blk"], entity_id_hint="top_blk"),
            EntityMaskHint2D("c0", mask_bool_hw=m2["new_blk"], entity_id_hint="new_blk"),
        ],
    )
    d02 = rt.compute_scene_delta(s0["cursor"], s2["cursor"])
    assert d02.entity_deltas["top_blk"].delta_class == "lifted", d02.entity_deltas["top_blk"]
    assert rt.snapshot().entity_states_3d["top_blk"].supported_by == ()


def test_m2_volumetric_update_and_diff_latency_budget() -> None:
    """Verify M2 CPU latency targets: entity graph update p50 <= 6.0 ms and SceneStateDiff p50 <= 0.8 ms."""
    boxes = [
        {"name": f"b{i}", "center": (-0.20 + 0.08 * i, -0.05 + 0.05 * (i % 2), 0.04), "extents": (0.055, 0.055, 0.08), "color": (60 + 30 * i, 120, 200 - 25 * i)}
        for i in range(6)
    ]
    f0, _ = _render_opencv_rgbd("c0", (0.0, -0.38, 0.65), (0.0, 0.0, 0.03), boxes=boxes, width=160, height=128)
    f1, _ = _render_opencv_rgbd("c1", (0.0, 0.38, 0.65), (0.0, 0.0, 0.03), boxes=boxes, width=160, height=128)
    views = [
        CalibratedViewAdapter(f0.camera_id, f0.rgb_u8, f0.depth_m, f0.intrinsics_3x3, f0.world_from_camera_4x4),
        CalibratedViewAdapter(f1.camera_id, f1.rgb_u8, f1.depth_m, f1.intrinsics_3x3, f1.world_from_camera_4x4),
    ]

    # Warmup
    res0 = build_volumetric_entity_graph(views, support_plane_z_m=0.0, stride=2)
    assert len(res0.entity_states_3d) == 6

    update_ms: list[float] = []
    prev = res0.entity_states_3d
    for _ in range(30):
        r = build_volumetric_entity_graph(views, support_plane_z_m=0.0, prev_states=prev, stride=2)
        update_ms.append(r.latency_ms)
        prev = r.entity_states_3d

    diff_ms: list[float] = []
    for _ in range(50):
        d = compute_scene_delta(
            res0.entity_states_3d,
            prev,
            before_cursor={"scene_id": "s", "epoch": 0, "revision": 1},
            after_cursor={"scene_id": "s", "epoch": 0, "revision": 2},
            before_edges=res0.relation_edges,
            after_edges=res0.relation_edges,
            after_views=views,
        )
        diff_ms.append(d.latency_ms)

    upd_p50 = float(np.percentile(update_ms, 50))
    upd_p95 = float(np.percentile(update_ms, 95))
    dif_p50 = float(np.percentile(diff_ms, 50))
    dif_p95 = float(np.percentile(diff_ms, 95))
    scale = _latency_budget_scale()
    print(f"[M2 Latency] update p50={upd_p50:.3f}ms p95={upd_p95:.3f}ms | diff p50={dif_p50:.3f}ms p95={dif_p95:.3f}ms (scale={scale}x)")
    assert upd_p50 <= 6.0 * scale, f"Volumetric entity graph update p50 {upd_p50:.3f} ms exceeded {6.0 * scale:.1f} ms target"
    assert dif_p50 <= 0.8 * scale, f"compute_scene_delta p50 {dif_p50:.3f} ms exceeded {0.8 * scale:.2f} ms target"


def test_mask_free_entity_ids_monotonic_after_clear_and_snapshot_eviction():
    """Regression for es-dgd: cleared mask-free entity IDs must never be reused within an epoch.

    Covers:
      1. Pure RGB-D clear-and-reappear with a different-colored object (no false `translated`).
      2. Continuous small displacement of the same visible object still yields `translated`.
      3. Occlusion still retains `occluded_unknown` while a new visible object gets a fresh ID.
      4. Monotonic ID safety across >max_retained_snapshots commits after history eviction,
         and clean sequence restart after explicit epoch `reset()`.
    """

    def _overhead_tabletop_frame(
        left_px: int | None,
        color: tuple[int, int, int] = (210, 60, 30),
        height_m: float = 0.08,
        exclude_box: tuple[int, int, int, int] | None = None,
    ) -> RGBDFrameInput:
        rgb = np.full((96, 96, 3), 150, dtype=np.uint8)
        depth = np.full((96, 96), 0.60, dtype=np.float32)
        if left_px is not None:
            rgb[36:60, left_px : left_px + 16] = color
            depth[36:60, left_px : left_px + 16] = 0.60 - height_m
        excl = None
        if exclude_box is not None:
            v0, v1, u0, u1 = exclude_box
            excl = np.zeros((96, 96), dtype=np.bool_)
            excl[v0:v1, u0:u1] = True
        return RGBDFrameInput(
            camera_id="overhead",
            rgb_u8=rgb,
            depth_m=depth,
            intrinsics_3x3=np.array([[150.0, 0.0, 48.0], [0.0, 150.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            world_from_camera_4x4=np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.60],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            exclude_mask=excl,
        )

    # 1. Exact es-dgd repro: red block -> cleared empty table -> blue block far away
    rt = EvidenceSceneRuntime(frame_id="world")
    r1 = rt.ingest_frames([_overhead_tabletop_frame(8, (210, 60, 30), height_m=0.08)], clock_id="demo", observation_ns=10_000_000)
    r2 = rt.ingest_frames([_overhead_tabletop_frame(None)], clock_id="demo", observation_ns=20_000_000)
    r3 = rt.ingest_frames([_overhead_tabletop_frame(72, (20, 45, 230), height_m=0.08)], clock_id="demo", observation_ns=30_000_000)

    assert sorted(r1["entity_states_3d"].keys()) == ["obj_0"]
    assert sorted(r2["entity_states_3d"].keys()) == []
    assert sorted(r3["entity_states_3d"].keys()) == ["obj_1"]

    d12 = rt.compute_scene_delta(r1["cursor"], r2["cursor"])
    assert d12.entity_deltas["obj_0"].delta_class == "disappeared_observed_free"

    d23 = rt.compute_scene_delta(r2["cursor"], r3["cursor"])
    assert d23.entity_deltas["obj_1"].delta_class == "appeared"

    d13 = rt.compute_scene_delta(r1["cursor"], r3["cursor"])
    assert set(d13.entity_deltas.keys()) == {"obj_0", "obj_1"}
    assert d13.entity_deltas["obj_0"].delta_class == "disappeared_observed_free"
    assert d13.entity_deltas["obj_1"].delta_class == "appeared"

    # 2. Same object continuously visible undergoing a small shift still reports `translated`
    rt_move = EvidenceSceneRuntime(frame_id="world")
    m1 = rt_move.ingest_frames([_overhead_tabletop_frame(40, (210, 60, 30), height_m=0.04)], clock_id="demo", observation_ns=10_000_000)
    m2 = rt_move.ingest_frames([_overhead_tabletop_frame(48, (210, 60, 30), height_m=0.04)], clock_id="demo", observation_ns=20_000_000)
    assert list(m1["entity_states_3d"].keys()) == ["obj_0"]
    assert list(m2["entity_states_3d"].keys()) == ["obj_0"]
    dm = rt_move.compute_scene_delta(m1["cursor"], m2["cursor"])
    assert dm.entity_deltas["obj_0"].delta_class == "translated"
    assert dm.entity_deltas["obj_0"].translation_norm_m is not None and dm.entity_deltas["obj_0"].translation_norm_m > 0.02

    # 3. Occluded object retains uncertainty (`occluded_unknown`) while a new visible object gets a fresh ID
    rt_occ = EvidenceSceneRuntime(frame_id="world")
    o1 = rt_occ.ingest_frames([_overhead_tabletop_frame(8, (210, 60, 30), height_m=0.08)], clock_id="demo", observation_ns=10_000_000)
    # Mask/occlude the left region [28:68, 0:30] while introducing a blue object on the right at x=72
    o2 = rt_occ.ingest_frames(
        [_overhead_tabletop_frame(72, (20, 45, 230), height_m=0.08, exclude_box=(28, 68, 0, 30))],
        clock_id="demo",
        observation_ns=20_000_000,
    )
    assert o2["entity_states_3d"]["obj_0"]["visibility"] == "occluded"
    assert "obj_1" in o2["entity_states_3d"] and o2["entity_states_3d"]["obj_1"]["visibility"] == "verified"
    do12 = rt_occ.compute_scene_delta(o1["cursor"], o2["cursor"])
    assert do12.entity_deltas["obj_0"].delta_class == "occluded_unknown"
    assert do12.entity_deltas["obj_1"].delta_class == "appeared"

    # 4. Monotonic ID safety across snapshot/RGB-D history eviction in the same epoch, and reset on new epoch
    rt_evict = EvidenceSceneRuntime(frame_id="world", max_retained_rgbd_revisions=2)
    seen_ids: set[str] = set()
    ts = 10_000_000
    # Push > max_retained_snapshots (256) commits via 135 clear/appear pairs (= 270 commits)
    for cycle in range(135):
        ts += 10_000_000
        ra = rt_evict.ingest_frames(
            [_overhead_tabletop_frame(8 if cycle % 2 == 0 else 72, (210, 60, 30) if cycle % 2 == 0 else (20, 45, 230), height_m=0.08)],
            clock_id="demo",
            observation_ns=ts,
            enable_clearance_field=False,
        )
        eids = list(ra["entity_states_3d"].keys())
        assert len(eids) == 1
        assert eids[0] not in seen_ids, f"Entity ID {eids[0]!r} reused in same epoch at cycle {cycle}"
        assert eids[0] == f"obj_{cycle}"
        seen_ids.add(eids[0])
        ts += 10_000_000
        rb = rt_evict.ingest_frames(
            [_overhead_tabletop_frame(None)],
            clock_id="demo",
            observation_ns=ts,
            enable_clearance_field=False,
        )
        assert rb["entity_states_3d"] == {}

    # Confirm early SceneStore snapshot was evicted (rev 1 no longer retained) while sequence stayed strictly monotonic
    assert len(rt_evict._store._snapshots) <= rt_evict._store._max_retained_snapshots
    assert rt_evict._store.snapshot().cursor.revision >= 270
    ts += 10_000_000
    r_post = rt_evict.ingest_frames([_overhead_tabletop_frame(8, (210, 60, 30), height_m=0.08)], clock_id="demo", observation_ns=ts)
    assert list(r_post["entity_states_3d"].keys()) == ["obj_135"]

    # After explicit epoch reset(), a new epoch restarts cleanly at obj_0
    rt_evict.reset(reason="new_episode")
    r_new_epoch = rt_evict.ingest_frames([_overhead_tabletop_frame(8, (210, 60, 30), height_m=0.08)], clock_id="demo", observation_ns=10_000_000)
    assert r_new_epoch["cursor"]["epoch"] > r_post["cursor"]["epoch"]
    assert list(r_new_epoch["entity_states_3d"].keys()) == ["obj_0"]


def test_es_1dt_mask_free_vertical_air_gap_splits_airborne_overhanging_and_cup_tree_branch() -> None:
    """es-1dt: Mask-free clustering splits XY-overlapping airborne objects and overhanging cup-tree branches via Z air gap."""
    # 1. Airborne block directly overhanging a lower tabletop block (heavily overlapping in XY, 8 cm Z air gap)
    air_boxes = [
        {"name": "lower_blk", "center": (0.00, 0.00, 0.03), "extents": (0.07, 0.07, 0.06), "color": (215, 55, 50)},
        {"name": "upper_blk", "center": (0.015, 0.00, 0.17), "extents": (0.07, 0.07, 0.06), "color": (45, 110, 225)},
    ]
    f0, _ = _render_opencv_rgbd("c0", (-0.34, -0.36, 0.36), (0.0, 0.0, 0.10), boxes=air_boxes, width=180, height=140)
    f1, _ = _render_opencv_rgbd("c1", (0.34, -0.36, 0.36), (0.0, 0.0, 0.10), boxes=air_boxes, width=180, height=140)
    views_air = [
        CalibratedViewAdapter(f0.camera_id, f0.rgb_u8, f0.depth_m, f0.intrinsics_3x3, f0.world_from_camera_4x4),
        CalibratedViewAdapter(f1.camera_id, f1.rgb_u8, f1.depth_m, f1.intrinsics_3x3, f1.world_from_camera_4x4),
    ]
    res_air = build_volumetric_entity_graph(views_air, support_plane_z_m=0.0, stride=1)
    assert len(res_air.entity_states_3d) == 2, res_air.entity_states_3d
    states_sorted = sorted(res_air.entity_states_3d.values(), key=lambda st: st.height.z_p50_m)
    lo_st, hi_st = states_sorted[0], states_sorted[1]
    assert lo_st.height.z_max_m <= 0.075 and lo_st.supported_by == ("plane:0",)
    assert hi_st.height.z_min_m >= 0.125 and hi_st.supported_by == ()
    assert any("rgbd_z_gap_split" in st.provenance_sources for st in states_sorted)

    # 2. Cup-tree branch overhanging a lower mug (XY overlap with branch, 10 cm vertical air gap, separated from trunk)
    cup_tree_boxes = [
        {"name": "trunk", "center": (-0.11, 0.00, 0.11), "extents": (0.035, 0.035, 0.22), "color": (165, 115, 70)},
        {"name": "branch", "center": (-0.03, 0.00, 0.185), "extents": (0.14, 0.03, 0.025), "color": (165, 115, 70)},
        {"name": "mug", "center": (0.02, 0.00, 0.035), "extents": (0.06, 0.06, 0.07), "color": (45, 185, 95)},
    ]
    ft0, _ = _render_opencv_rgbd("c0", (-0.28, -0.36, 0.48), (-0.03, 0.0, 0.08), boxes=cup_tree_boxes, width=180, height=140)
    ft1, _ = _render_opencv_rgbd("c1", (0.28, -0.36, 0.48), (-0.03, 0.0, 0.08), boxes=cup_tree_boxes, width=180, height=140)
    views_tree = [
        CalibratedViewAdapter(ft0.camera_id, ft0.rgb_u8, ft0.depth_m, ft0.intrinsics_3x3, ft0.world_from_camera_4x4),
        CalibratedViewAdapter(ft1.camera_id, ft1.rgb_u8, ft1.depth_m, ft1.intrinsics_3x3, ft1.world_from_camera_4x4),
    ]
    res_tree = build_volumetric_entity_graph(views_tree, support_plane_z_m=0.0, stride=1)
    assert len(res_tree.entity_states_3d) == 2, res_tree.entity_states_3d
    mug_candidates = [st for st in res_tree.entity_states_3d.values() if st.height.z_max_m <= 0.085 and st.obb.center_xyz_m[0] > -0.02]
    tree_candidates = [st for st in res_tree.entity_states_3d.values() if st.height.z_max_m >= 0.18]
    assert len(mug_candidates) == 1 and len(tree_candidates) == 1


def test_es_1dt_multi_support_plane_two_tier_shelf_and_multi_height_workstation() -> None:
    """es-1dt: Multi-support-plane filtering cleanly segments objects across two-tier shelves & multi-height workstations."""
    # 1. Two-tier shelf (table z=0.0 + upper shelf top z=0.22) with objects on BOTH tiers, NO explicit plane_hint!
    shelf_boxes = [
        # Thin horizontal upper shelf slab (44 cm x 24 cm, top at z=0.22 m)
        {"name": "upper_shelf", "center": (0.00, 0.00, 0.212), "extents": (0.44, 0.24, 0.016), "color": (175, 165, 150)},
        # Lower-tier block directly beneath the upper shelf (overlapping in XY!)
        {"name": "lower_obj", "center": (0.00, -0.04, 0.035), "extents": (0.06, 0.06, 0.07), "color": (215, 55, 50)},
        # Two distinct objects resting on top of the upper shelf
        {"name": "upper_left", "center": (-0.11, 0.00, 0.255), "extents": (0.06, 0.06, 0.07), "color": (45, 120, 225)},
        {"name": "upper_right", "center": (0.11, 0.00, 0.255), "extents": (0.06, 0.06, 0.07), "color": (55, 190, 90)},
    ]
    fs0, _ = _render_opencv_rgbd("c0", (-0.34, -0.48, 0.62), (0.0, 0.0, 0.12), boxes=shelf_boxes, width=200, height=160)
    fs1, _ = _render_opencv_rgbd("c1", (0.34, -0.48, 0.62), (0.0, 0.0, 0.12), boxes=shelf_boxes, width=200, height=160)
    views_shelf = [
        CalibratedViewAdapter(fs0.camera_id, fs0.rgb_u8, fs0.depth_m, fs0.intrinsics_3x3, fs0.world_from_camera_4x4),
        CalibratedViewAdapter(fs1.camera_id, fs1.rgb_u8, fs1.depth_m, fs1.intrinsics_3x3, fs1.world_from_camera_4x4),
    ]
    res_shelf = build_volumetric_entity_graph(views_shelf, support_plane_z_m=None, stride=1)
    planes_z = res_shelf.metrics["support_planes_z_m"]
    assert len(planes_z) == 2, planes_z
    assert abs(planes_z[0] - 0.0) <= 0.015 and abs(planes_z[1] - 0.22) <= 0.015
    assert len(res_shelf.entity_states_3d) == 3, res_shelf.entity_states_3d
    lower_objs = [st for st in res_shelf.entity_states_3d.values() if st.height.z_p50_m < 0.12]
    upper_objs = [st for st in res_shelf.entity_states_3d.values() if st.height.z_p50_m > 0.22]
    assert len(lower_objs) == 1 and lower_objs[0].supported_by == ("plane:0",)
    assert len(upper_objs) == 2 and all(st.supported_by == ("plane:1",) for st in upper_objs)
    assert all(abs(st.height.support_plane_z_m - 0.22) <= 0.015 for st in upper_objs)

    # 2. Multi-height workstation: floor z=0.0 with floor object + raised counter slab z=0.28 with 2 distinct mugs
    ws_boxes = [
        {"name": "floor_crate", "center": (-0.28, 0.00, 0.045), "extents": (0.08, 0.08, 0.09), "color": (215, 140, 45)},
        # Solid raised counter block (44 cm x 32 cm, top at z=0.28 m)
        {"name": "counter_island", "center": (0.18, 0.00, 0.14), "extents": (0.44, 0.32, 0.28), "color": (165, 165, 170)},
        {"name": "mug_a", "center": (0.08, 0.00, 0.315), "extents": (0.06, 0.06, 0.07), "color": (220, 50, 50)},
        {"name": "mug_b", "center": (0.26, 0.00, 0.315), "extents": (0.06, 0.06, 0.07), "color": (45, 115, 225)},
    ]
    fw0, _ = _render_opencv_rgbd("c0", (-0.28, -0.60, 0.78), (0.02, 0.0, 0.16), boxes=ws_boxes, width=220, height=160)
    fw1, _ = _render_opencv_rgbd("c1", (0.36, -0.60, 0.78), (0.02, 0.0, 0.16), boxes=ws_boxes, width=220, height=160)
    views_ws = [
        CalibratedViewAdapter(fw0.camera_id, fw0.rgb_u8, fw0.depth_m, fw0.intrinsics_3x3, fw0.world_from_camera_4x4),
        CalibratedViewAdapter(fw1.camera_id, fw1.rgb_u8, fw1.depth_m, fw1.intrinsics_3x3, fw1.world_from_camera_4x4),
    ]
    res_ws = build_volumetric_entity_graph(views_ws, support_plane_z_m=None, stride=1)
    ws_planes = res_ws.metrics["support_planes_z_m"]
    assert len(ws_planes) == 2, ws_planes
    assert abs(ws_planes[0] - 0.0) <= 0.015 and abs(ws_planes[1] - 0.28) <= 0.015
    # Floor crate MUST NOT be dropped, and BOTH counter mugs MUST stay cleanly separated on plane:1 (not merged with island!)
    floor_ents = [st for st in res_ws.entity_states_3d.values() if st.obb.center_xyz_m[0] < -0.15 and st.height.z_p50_m < 0.15]
    counter_mugs = [st for st in res_ws.entity_states_3d.values() if st.height.z_p50_m > 0.28]
    assert len(floor_ents) == 1 and floor_ents[0].supported_by == ("plane:0",)
    assert len(counter_mugs) == 2 and all(st.supported_by == ("plane:1",) for st in counter_mugs)
    assert all(abs(st.height.support_plane_z_m - 0.28) <= 0.015 for st in counter_mugs)
