"""Pillar 1 Volumetric Entity Graph: clustering, unmerging, residuals, anti-split 3D, LRU eviction, mask dedup, and SceneStateDiff."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pytest
from scipy import ndimage

from evidencescene import (
    EffectorSpec,
    EffectorState,
    GripperSpec,
    IngestConfig,
    LifecycleUpdate,
    PlaneHint,
    ReceptacleSpec,
    RegionMergeParams,
    RevisionConflict,
    RobotSpec,
    RobotState,
    SceneCapacityError,
    SceneClient,
    TrackConfig,
)
from evidencescene.spatial_runtime import EvidenceSceneRuntime, RGBDFrameInput
from evidencescene.spatial_state import EntityLifecycleRecord, SceneStore
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    build_volumetric_entity_graph,
    compute_scene_delta,
)
from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneHTTPServer, SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D

from evidencescene.protocol.requests import ContactProposalParams, SceneOpenParams


# --- Consolidated from test_v4_m2_volumetric_entity_graph.py ---

def _latency_budget_scale() -> float:
    raw = os.environ.get("EVIDENCESCENE_BUDGET_SCALE")
    if raw:
        return max(1.0, float(raw))
    in_ci = os.environ.get("CI", "").lower() in ("1", "true", "yes") or os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if not in_ci:
        return 1.0
    return 4.5 if os.environ.get("EVIDENCESCENE_DISABLE_NATIVE") == "1" else 3.5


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
            EntityMaskHint2D("c0", mask_bool_hw=m0a["block_a"], entity_id_hint="block_a", concept_label="component", source_id="gdino"),
            EntityMaskHint2D("c1", mask_bool_hw=m0b["block_a"], entity_id_hint="block_a", concept_label="component", source_id="gdino"),
            EntityMaskHint2D("c0", mask_bool_hw=m0a["block_b"], entity_id_hint="block_b", concept_label="component", source_id="gdino"),
            EntityMaskHint2D("c1", mask_bool_hw=m0b["block_b"], entity_id_hint="block_b", concept_label="component", source_id="gdino"),
            EntityMaskHint2D("c0", mask_bool_hw=m0a["block_far"], entity_id_hint="block_far", source_id="gdino"),
        ],
    )
    snap0 = rt.snapshot()
    assert set(snap0.entity_states_3d.keys()) == {"block_a", "block_b", "block_far"}
    assert snap0.entity_states_3d["block_a"].metrics["label_ambiguity"]
    assert snap0.entity_states_3d["block_a"].concept_label is None
    assert snap0.entity_states_3d["block_far"].concept_label is None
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


def test_es_fph_inferred_support_extent_is_marked_as_conservative() -> None:
    """A support hypothesis that extends an OBB to a container floor must say so.

    The observed top of the cube is at z=0.075 m while its published OBB is extended down
    to the bowl floor (z=0.012 m). Downstream consumers must be able to tell the
    conserved support hypothesis from measured material extent (es-fph).
    """
    bowl = {"name": "bowl", "center": (0.0, 0.0, 0.04), "extents": (0.18, 0.18, 0.08),
            "wall_m": 0.016, "floor_m": 0.012, "color": (210, 210, 220)}
    cube = {"name": "cube", "center": (0.0, 0.0, 0.065), "extents": (0.05, 0.05, 0.02),
            "color": (220, 50, 50)}
    frame, _ = _render_opencv_rgbd(
        "top", (0.0, -0.02, 0.62), (0.0, 0.0, 0.03),
        boxes=[cube], hollow_boxes=[bowl],
    )
    rt = EvidenceSceneRuntime("world")
    rt.ingest_frames(
        [frame],
        clock_id="sim-clk",
        observation_ns=100,
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        enable_entity_graph=True,
    )
    states = rt.snapshot().entity_states_3d
    assert len(states) == 2, list(states)
    inner = min(states.values(), key=lambda state: state.obb.xy_area_m2())
    outer = max(states.values(), key=lambda state: state.obb.xy_area_m2())

    assert outer.entity_id in inner.contained_in
    assert inner.obb_extent_provenance == "conservative_inferred_space"
    assert inner.obb_extent_underdetermined == "partial_support"
    assert any(
        source.startswith("support_hypothesis:container_floor:")
        for source in inner.provenance_sources
    ), inner.provenance_sources

    payload = inner.to_dict()
    assert payload["obb_extent_provenance"] == "conservative_inferred_space"
    assert payload["obb_extent_underdetermined"] == "partial_support"

    # The observed height remains the measured top; it is not silently widened to the OBB.
    assert inner.height.z_min_m == pytest.approx(0.075, abs=1e-6)
    assert inner.height.z_max_m == pytest.approx(0.075, abs=1e-6)
    obb_z_min = inner.obb.center_xyz_m[2] - 0.5 * inner.obb.extents_xyz_m[2]
    assert obb_z_min < inner.height.z_min_m - 0.02

    assert outer.obb_extent_provenance == "observed_material"
    assert outer.obb_extent_underdetermined is None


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



# --- Consolidated from test_v41_part_b_tracking_wrist_and_residuals.py ---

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

    instances = client.open_scene("independent_instances")
    third_box = ((-0.035, 0.035, 0.09, 0.16, 0.0, 0.065), (90, 155, 80))
    multi_frame, masks = _render_frame(
        "main", cam_pos=cam_main, target=tgt, boxes=[red_box, yellow_box_0, third_box],
        width=200, height=160, observation_ns=10_000_000, return_box_masks=True,
    )
    instance_ids = ("track_7", "track_42", "track_13")
    instances.writer.ingest_frames(
        [multi_frame],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("main", mask_bool_hw=mask, entity_id_hint=eid, concept_label="component")
            for eid, mask in zip(instance_ids, masks)
        ],
    )
    observed = instances.queries.entities().entity_states_3d
    assert all(observed[eid]["concept_label"] == "component" for eid in instance_ids)

    # Supply 2D mask hint ONLY for red_box (yellow_box is an unmasked 2D detector miss!)
    mask_red_main = EntityMaskHint2D(camera_id="main", mask_bool_hw=m_main_0[0], entity_id_hint="red_box", concept_label="component")
    scene.writer.ingest_frames(
        [f_main_0, f_side_0],
        config=IngestConfig(
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[mask_red_main],
    )

    # Default include_projected_bboxes=True populates clamped boxes on BOTH labeled & residual entities across BOTH cameras!
    st0 = scene.queries.entities().entity_states_3d
    assert "red_box" in st0 and "res_0000" in st0, st0.keys()
    red_st = st0["red_box"]
    res_st = st0["res_0000"]

    assert red_st["concept_label"] == "component"
    assert res_st["concept_label"] is None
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

    # Direct one-call propose_contacts (+ embedded grasp_geometry) on unbound residual `res_0000` (auto-seed from Pillar 1!)
    aff_res = scene.queries.propose_contacts("res_0000", ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.085), include_grasp_geometry=True))
    assert aff_res.best_candidate is not None, aff_res
    assert aff_res.metrics["obb_source"] == "pillar1_entity_id", aff_res
    gg_res = aff_res.grasp_geometry
    assert gg_res is not None and gg_res["grasp_xyz_m"] is not None, gg_res

    # Unknown / absent entity STILL fails closed with `entity_not_bound_and_no_seed_provided`!
    aff_missing = scene.queries.propose_contacts("does_not_exist", ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.085)))
    assert aff_missing.status == "unknown"
    assert aff_missing.reason == "entity_not_bound_and_no_seed_provided"

    # include_projected_bboxes=False omits projected_bboxes_by_cam cleanly
    st_no_bbox = scene.queries.entities(include_projected_bboxes=False).entity_states_3d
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
        config=IngestConfig(
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="main", mask_bool_hw=m_main_1[0], entity_id_hint="red_box")],
    )
    st1 = scene.queries.entities().entity_states_3d
    assert set(st1.keys()) == {"red_box", "res_0000"}, f"Residual ID drifted across frames: {st1.keys()}"
    assert st1["res_0000"]["is_residual"] is True

    # Promote `res_0000` -> `yellow_mug` via `bind_entity` using the center of its projected 2D bbox!
    bx0, by0, bx1, by1 = st1["res_0000"]["projected_bboxes_by_cam"]["main"]
    u_pick, v_pick = (bx0 + bx1) // 2, (by0 + by1) // 2
    bind_res = scene.writer.bind_entity("yellow_mug", "main", (u_pick, v_pick))
    assert bind_res.status == "ok"
    assert bind_res.data["bound"] is not None

    st_promoted = scene.queries.entities().entity_states_3d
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
        config=IngestConfig(
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="main", mask_bool_hw=m_main_2[0], entity_id_hint="red_box")],
    )
    st2 = scene.queries.entities().entity_states_3d
    assert set(st2.keys()) == {"red_box", "yellow_mug"}, st2.keys()
    assert st2["yellow_mug"]["is_residual"] is False
    assert st2["yellow_mug"]["promoted_from_residual_id"] == "res_0000"



# --- Consolidated from test_v42_part_b_unmerge_grasp_z_and_stacking.py ---

def _v42_part_b_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    spheres: list[tuple[tuple[float, float, float], float, tuple[int, int, int]]] = (),
    rings: list[tuple[tuple[float, float], float, float, float, float, tuple[int, int, int]]] = (),
    wedges: list[tuple[tuple[float, float, float, float], float, float, tuple[int, int, int]]] = (),
    width: int = 220,
    height: int = 180,
    fx: float = 260.0,
    fy: float = 260.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    """Analytical calibrated raytracer supporting boxes, spheres, hollow rings, and steep triangular wedges."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v42_part_b_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)

    # Axis-aligned boxes
    for (x0, x1, y0, y1, z0, z1), col in boxes:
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

    # Solid spheres: ((cx, cy, cz), radius, rgb)
    for center, radius, col in spheres:
        oc = ori[None, :] - np.asarray(center, dtype=np.float64)[None, :]
        a = np.sum(dirs_w * dirs_w, axis=1)
        b = 2.0 * np.sum(oc * dirs_w, axis=1)
        c_val = np.sum(oc * oc, axis=1) - float(radius) ** 2
        disc = b * b - 4.0 * a * c_val
        valid_s = disc >= 0.0
        sqrt_d = np.sqrt(np.maximum(disc, 0.0))
        t_hit = (-b - sqrt_d) / (2.0 * a)
        hit = valid_s & (t_hit >= min_depth_m) & (t_hit < t_best)
        t_best = np.where(hit, t_hit, t_best)
        rgb[hit] = col

    # Hollow cylindrical bowls/cups: ((cx, cy), r_in, r_out, z_floor, z_rim, rgb)
    for (rcx, rcy), r_in, r_out, z_fl, z_rm, col in rings:
        # Approximate hollow bowl with top ring + outer/inner cylindrical walls + inner floor disk
        for z_top, r0, r1 in ((z_rm, r_in, r_out), (z_fl + 0.008, 0.0, r_out)):
            t_pl = np.where(dz < -1e-5, (z_top - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
            p_pl = ori[None, :] + t_pl[:, None] * dirs_w
            rr = np.hypot(p_pl[:, 0] - rcx, p_pl[:, 1] - rcy)
            hit = (t_pl >= min_depth_m) & (t_pl < t_best) & (rr >= r0) & (rr <= r1)
            t_best = np.where(hit, t_pl, t_best)
            rgb[hit] = col
        # Vertical cylinder shells (outer and inner wall)
        ox, oy = ori[0] - rcx, ori[1] - rcy
        a_xy = dirs_w[:, 0] ** 2 + dirs_w[:, 1] ** 2
        b_xy = 2.0 * (ox * dirs_w[:, 0] + oy * dirs_w[:, 1])
        for rad in (r_out, r_in):
            c_xy = ox * ox + oy * oy - rad * rad
            disc = b_xy * b_xy - 4.0 * a_xy * c_xy
            ok_c = (a_xy > 1e-9) & (disc >= 0.0)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sgn in (-1.0, 1.0):
                t_c = (-b_xy + sgn * sq) / np.where(a_xy > 1e-9, 2.0 * a_xy, 1.0)
                z_c = ori[2] + t_c * dirs_w[:, 2]
                hit = ok_c & (t_c >= min_depth_m) & (t_c < t_best) & (z_c >= z_fl) & (z_c <= z_rm)
                t_best = np.where(hit, t_c, t_best)
                rgb[hit] = col

    # Steep triangular-ridge wedges (for unstable slope testing): ((x0, x1, y0, y1), z_base, z_peak, rgb)
    for (wx0, wx1, wy0, wy1), z_base, z_peak, col in wedges:
        # Two sloped roof planes meeting at a razor-sharp central X ridge x_mid = 0.5*(wx0+wx1)
        x_mid = 0.5 * (wx0 + wx1)
        half_w = max(1e-4, 0.5 * (wx1 - wx0))
        slope = (z_peak - z_base) / half_w
        # Left slope: z = z_base + slope * (x - wx0) -> dz_ray*t - slope*dx_ray*t = z_base - ori_z + slope*(ori_x - wx0)
        denom_l = dirs_w[:, 2] - slope * dirs_w[:, 0]
        t_l = np.where(np.abs(denom_l) > 1e-6, (z_base - ori[2] + slope * (ori[0] - wx0)) / np.where(np.abs(denom_l) > 1e-6, denom_l, 1.0), np.inf)
        p_l = ori[None, :] + t_l[:, None] * dirs_w
        hit_l = (t_l >= min_depth_m) & (t_l < t_best) & (p_l[:, 0] >= wx0) & (p_l[:, 0] <= x_mid) & (p_l[:, 1] >= wy0) & (p_l[:, 1] <= wy1)
        t_best = np.where(hit_l, t_l, t_best)
        rgb[hit_l] = col
        # Right slope: z = z_peak - slope * (x - x_mid) -> dz_ray*t + slope*dx_ray*t = z_peak - ori_z - slope*(ori_x - x_mid)
        denom_r = dirs_w[:, 2] + slope * dirs_w[:, 0]
        t_r = np.where(np.abs(denom_r) > 1e-6, (z_peak - ori[2] - slope * (ori[0] - x_mid)) / np.where(np.abs(denom_r) > 1e-6, denom_r, 1.0), np.inf)
        p_r = ori[None, :] + t_r[:, None] * dirs_w
        hit_r = (t_r >= min_depth_m) & (t_r < t_best) & (p_r[:, 0] >= x_mid) & (p_r[:, 0] <= wx1) & (p_r[:, 1] >= wy0) & (p_r[:, 1] <= wy1)
        t_best = np.where(hit_r, t_r, t_best)
        rgb[hit_r] = col

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    return CalibratedRGBDFrame(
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


def _bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.140, color=(85, 115, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def _assert_explicit_grasp_z_fields(prop: dict, *, expected_top_z: float, tol_top: float = 0.010) -> None:
    assert prop["top_surface_z_m"] is not None, prop
    assert prop["pinch_z_m"] is not None, prop
    assert prop["grasp_depth_below_top_m"] is not None, prop
    assert abs(float(prop["pinch_z_m"]) - float(prop["grasp_xyz_m"][2])) < 1e-6, prop
    assert abs(float(prop["top_surface_z_m"]) - expected_top_z) <= tol_top, (prop, expected_top_z)
    expected_depth = float(prop["top_surface_z_m"]) - float(prop["pinch_z_m"])
    assert float(prop["grasp_depth_below_top_m"]) >= 0.0, prop
    assert abs(float(prop["grasp_depth_below_top_m"]) - expected_depth) <= 1e-5, prop


def test_v42_p0_2_crowded_pile_unmerging_color_height_and_dome_valleys() -> None:
    """P0-2b: Crowded-pile 3D cluster unmerging splits touching multi-color, multi-height, and domed piles without over-splitting singles."""
    svc = SceneService()
    client = SceneClient.in_process(svc)

    # --- (a) 3 touching differently-colored cubes (0 mm gap!) inside a registered bin ---
    scene_bin = client.open_scene("pile_bin_color")
    bx0, bx1, by0, by1 = 0.00, 0.22, -0.09, 0.09
    bin_walls = _bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.014, rim_z=0.130)
    # 3 touching 4.5 cm cubes flush side-by-side (0 mm gap!): red, blue, green
    cube_red = ((0.035, 0.080, -0.024, 0.024, 0.0, 0.050), (225, 45, 45))
    cube_blue = ((0.080, 0.125, -0.024, 0.024, 0.0, 0.050), (45, 75, 225))
    cube_green = ((0.125, 0.170, -0.024, 0.024, 0.0, 0.050), (45, 210, 75))

    f_wr = _render_scene(
        "wrist",
        cam_pos=(0.11, -0.02, 0.40),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, cube_red, cube_blue, cube_green],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        mount="wrist",
        observation_ns=10_000_000,
    )
    svc.get_runtime(scene_bin.scene_id).ingest_frames(
        [f_wr],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
        unmerge_crowded_clusters="off",
    )
    scene_bin.writer.upsert_receptacle(
        ReceptacleSpec(
            "pile_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.130,
            wall_peel_m=0.018,
        )
    )

    # With unmerge_crowded_clusters=False (internal knob ablation) -> naive 2D CC merges all 3 touching cubes into 1 blob!
    m_off = svc.get_runtime(scene_bin.scene_id).merge_region_observation(
        "pile_bin",
        [f_wr],
        evaluator=svc._scenes["pile_bin_color"].evaluator,
        replace=True,
        unmerge_crowded_clusters=False,
        observation_ns=20_000_000,
    )
    assert len(m_off["interior_entity_ids"]) == 1, f"Expected 1 merged blob when unmerging off, got {m_off}"

    # Default public update_region_memory (unmerge enabled) -> cleanly unmerges into 3 distinct graspable entities!
    m_on = scene_bin.writer.update_region_memory(
        RegionMergeParams(
            "pile_bin",
            replace=True,
            observation_ns=30_000_000,
        ),
        [f_wr],
    )
    assert len(m_on.data["interior_entity_ids"]) == 3, f"Expected 3 unmerged cubes, got {m_on}"
    states = scene_bin.queries.entities().entity_states_3d
    xs = sorted(float(states[eid]["obb"]["center_xyz_m"][0]) for eid in m_on.data["interior_entity_ids"])
    for got_x, exp_x in zip(xs, (0.0575, 0.1025, 0.1475)):
        assert abs(got_x - exp_x) <= 0.014, (xs, (0.0575, 0.1025, 0.1475))
    aff_analyzer = svc._scenes["pile_bin_color"].affordance
    for eid in m_on.data["interior_entity_ids"]:
        assert "rgbd_pile_unmerged" in states[eid]["provenance_sources"], states[eid]["provenance_sources"]
        aff = aff_analyzer.query_entity_affordances(
            eid,
            max_jaw_width_m=0.085,
            check_neighbor_clearance=False,
        )
        assert aff.decision == "ready" and aff.best_proposal is not None, (eid, aff)
        bp = aff.best_proposal
        _assert_explicit_grasp_z_fields(
            {
                "top_surface_z_m": bp.top_surface_z_m,
                "pinch_z_m": bp.pinch_z_m,
                "grasp_depth_below_top_m": bp.grasp_depth_below_top_m,
                "grasp_xyz_m": bp.grasp_xyz_m,
            },
            expected_top_z=0.050,
            tol_top=0.010,
        )

    # Also verify default ingest_frames (unmerge_crowded_clusters="auto") unmerges touching tabletop cubes
    scene_tbl = client.open_scene("pile_table_auto")
    f_tbl = _render_scene(
        "overhead",
        cam_pos=(0.10, -0.05, 0.48),
        target=(0.10, 0.0, 0.02),
        boxes=[cube_red, cube_blue, cube_green],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    svc.get_runtime(scene_tbl.scene_id).ingest_frames(
        [f_tbl],
        plane_hint=PlaneHint.horizontal(0.0),
        unmerge_crowded_clusters="off",
    )
    assert len(scene_tbl.queries.entities().entity_states_3d) == 1

    scene_tbl.reset(reason="check_auto_unmerge")
    scene_tbl.writer.ingest_frames(
        [f_tbl],
        plane_hint=PlaneHint.horizontal(0.0),
    )
    tbl_states = scene_tbl.queries.entities().entity_states_3d
    assert len(tbl_states) == 3, list(tbl_states.keys())
    assert all("rgbd_pile_unmerged" in st["provenance_sources"] for st in tbl_states.values())

    # --- (b) 2 touching SAME-COLOR blocks of DIFFERENT heights (0 mm gap!) ---
    scene_h = client.open_scene("pile_same_color_height")
    beige = (195, 175, 145)
    tall_blk = ((-0.055, -0.005, -0.025, 0.025, 0.0, 0.085), beige)
    short_blk = ((-0.005, 0.045, -0.025, 0.025, 0.0, 0.042), beige)
    f_h = _render_scene(
        "overhead",
        cam_pos=(0.0, -0.04, 0.48),
        target=(0.0, 0.0, 0.03),
        boxes=[tall_blk, short_blk],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_h.writer.ingest_frames(
        [f_h],
        plane_hint=PlaneHint.horizontal(0.0),
    )
    h_states = scene_h.queries.entities().entity_states_3d
    assert len(h_states) == 2, f"Expected 2 height-step unmerged same-color blocks, got {len(h_states)}"
    assert all("rgbd_pile_unmerged" in st["provenance_sources"] for st in h_states.values())

    # --- (c) 2 touching SAME-COLOR domed spheres of IDENTICAL height ---
    scene_d = client.open_scene("pile_same_color_domes")
    s1 = ((-0.028, 0.0, 0.029), 0.029, (210, 50, 50))
    s2 = ((0.028, 0.0, 0.029), 0.029, (210, 50, 50))
    f_d = _render_scene(
        "overhead",
        cam_pos=(0.0, -0.02, 0.46),
        target=(0.0, 0.0, 0.02),
        spheres=[s1, s2],
        width=240,
        height=190,
        fx=310.0,
        fy=310.0,
        observation_ns=10_000_000,
    )
    scene_d.writer.ingest_frames(
        [f_d],
        plane_hint=PlaneHint.horizontal(0.0),
    )
    d_states = scene_d.queries.entities().entity_states_3d
    assert len(d_states) == 2, f"Expected 2 valley-unmerged same-color spheres, got {len(d_states)}"
    assert all("rgbd_pile_unmerged" in st["provenance_sources"] for st in d_states.values())

    # --- (d) Anti-over-segmentation negative guards: single large solid block & single concave bowl stay 1 entity! ---
    scene_single = client.open_scene("pile_negative_guards")
    single_box = ((-0.16, -0.04, -0.045, 0.045, 0.0, 0.070), (140, 165, 200))
    single_bowl = ((0.12, 0.0), 0.052, 0.068, 0.0, 0.068, (200, 120, 60))
    f_s = _render_scene(
        "overhead",
        cam_pos=(0.0, -0.10, 0.58),
        target=(0.0, 0.0, 0.03),
        boxes=[single_box],
        rings=[single_bowl],
        width=260,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    svc.get_runtime(scene_single.scene_id).ingest_frames(
        [f_s],
        plane_hint=PlaneHint.horizontal(0.0),
        unmerge_crowded_clusters="always",
    )
    s_states = scene_single.queries.entities().entity_states_3d
    assert len(s_states) == 2, f"Single box + single bowl must stay 2 entities (zero over-splitting), got {len(s_states)}"
    assert all("rgbd_pile_unmerged" not in st["provenance_sources"] for st in s_states.values())



# --- Consolidated from test_v44_slot_tier_rgb_ray_plane_and_stability.py ---

def _v44_slot_tier_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _v44_slot_tier_render_scene(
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
    T = _v44_slot_tier_look_at(cam_pos, target)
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


def test_v44_es_d2w_calibrated_rgb_only_ray_plane_and_cavity_dedup() -> None:
    """es-d2w: All-zero depth RGB-only overhead wrist cam recovers XY <= 3 mm, zero fake depth, label-agnostic dedup."""
    walls = _bin_boxes(0.14, 0.44, -0.14, 0.14, rim_z=0.080)
    # Two thin flat tiles sitting on z = 0.025 (centers at (0.24, -0.04) and (0.35, 0.05))
    true_a = (0.240, -0.040)
    true_b = (0.350, 0.050)
    tile_a = ((true_a[0] - 0.022, true_a[0] + 0.022, true_a[1] - 0.022, true_a[1] + 0.022, 0.0, 0.025), (215, 55, 50), "part_a")
    tile_b = ((true_b[0] - 0.022, true_b[0] + 0.022, true_b[1] - 0.022, true_b[1] + 0.022, 0.0, 0.025), (50, 185, 85), "part_b")

    # Overhead RGB-D view (for initial receptacle + scene setup)
    f_ov_rgbd, _ = _v44_slot_tier_render_scene("overhead_rgbd", cam_pos=(0.29, 0.0, 0.82), target=(0.29, 0.0, 0.02), boxes=[*walls, tile_a], observation_ns=1_000_000)

    # TWO calibrated RGB-only wrist cameras with ALL-ZERO depth_m!
    f_wrist_1, m_w1 = _v44_slot_tier_render_scene(
        "wrist_rgb_1",
        cam_pos=(0.28, -0.02, 0.42),
        target=(0.29, 0.00, 0.025),
        boxes=[*walls, tile_a, tile_b],
        mount="wrist",
        zero_depth=True,
        observation_ns=2_000_000,
    )
    f_wrist_2, m_w2 = _v44_slot_tier_render_scene(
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
    f_upward, _ = _v44_slot_tier_render_scene(
        "bad_cam",
        cam_pos=(0.29, 0.0, 0.40),
        target=(0.29, 0.0, 1.40),
        boxes=[],
        mount="wrist",
        zero_depth=True,
        observation_ns=3_000_000,
    )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("v44_d2w_rgb_plane")
    try:
        scene.writer.ingest_frames(
            [f_ov_rgbd],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        scene.writer.upsert_receptacle(
            ReceptacleSpec(
                "lab_bin",
                mode="container",
                bounds_xy_m=(0.14, 0.44, -0.14, 0.14),
                floor_z_m=0.0,
                rim_z_m=0.080,
                wall_peel_m=0.018,
            )
        )
        rt = svc.get_runtime(scene.scene_id)

        # 1. Pure read-only overhead RGB ray-plane projection helper: <= 3 mm XY accuracy & zero fabricated depth
        ref_single = rt.refine_entity_xy_from_overhead_rgb(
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
        ref_bad = rt.refine_entity_xy_from_overhead_rgb(
            [f_upward],
            mask_hints=[{"camera_id": "bad_cam", "mask_bool_hw": m_w1["part_a"]}],
            plane_z_m=0.025,
        )
        assert ref_bad["decision"] == "no_valid_projection"
        assert ref_bad["fabricated_depth"] is False

        # 3. Label-agnostic cross-camera 3D cavity deduplication (<= 4.5 cm) across 2 RGB-only views with DIFFERENT labels
        ref_multi = rt.refine_entity_xy_from_overhead_rgb(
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

        # 4. update_region_memory with RGB-only frames:
        #    - deduplicates wrist_rgb_1/wrist_rgb_2 `part_a` against EXISTING RGB-D cavity entity (`part_a`) regardless of label!
        #    - adds `part_b` honestly with depth_source="calibrated_rgb_ray_plane", voxel_count=0, fabricated_depth=False
        #    - writes ZERO fake voxels into ClearanceField (`merged_voxel_count == 0`)
        m_res = scene.writer.update_region_memory(
            RegionMergeParams("lab_bin", plane_z_m=0.025, dedup_radius_m=0.045),
            [f_wrist_1, f_wrist_2],
            mask_hints=[
                {"camera_id": "wrist_rgb_1", "mask_bool_hw": m_w1["part_a"], "entity_id_hint": "alt_label_a"},
                {"camera_id": "wrist_rgb_2", "mask_bool_hw": m_w2["part_a"], "entity_id_hint": "other_label_a"},
                {"camera_id": "wrist_rgb_1", "mask_bool_hw": m_w1["part_b"], "entity_id_hint": "wrist_only_b"},
            ],
        )
        assert m_res.status == "merged"
        assert m_res.data["ok"] is True
        assert m_res.data["depth_source"] == "calibrated_rgb_ray_plane"
        assert m_res.data["fabricated_depth"] is False
        assert m_res.data["merged_voxel_count"] == 0
        assert len(m_res.data["interior_entity_ids"]) == 2, f"Expected 2 deduplicated cavity entities, got {m_res}"
        assert m_res.data["deduplicated_count"] >= 2

        states = scene.queries.entities().entity_states_3d
        assert "wrist_only_b" in states
        assert states["wrist_only_b"]["voxel_count"] == 0
        assert states["wrist_only_b"]["metrics"]["depth_source"] == "calibrated_rgb_ray_plane"
        assert states["wrist_only_b"]["metrics"]["fabricated_depth"] is False

        # 5. RGB-only frame with NO masks fails closed cleanly (zero depth fabrication)
        m_empty = scene.writer.update_region_memory(RegionMergeParams("lab_bin"), [f_wrist_1], mask_hints=())
        assert m_empty.status == "no_valid_observation"
        assert m_empty.data["ok"] is False
        assert m_empty.data["fabricated_depth"] is False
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

    f_flat, m_flat = _v44_slot_tier_render_scene(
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
    f_bin_empty, m_bin_empty = _v44_slot_tier_render_scene(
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
    f_bin_both, m_bin_both = _v44_slot_tier_render_scene(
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
        sc1.writer.ingest_frames(
            [f_flat],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc1.writer.upsert_receptacle(
            ReceptacleSpec(
                "blue_towel",
                mode="surface",
                bounds_xy_m=(0.16, 0.36, -0.10, 0.10),
                floor_z_m=0.005,
                rim_z_m=0.005,
                support_plane_z_m=0.0,
                wall_peel_m=0.0,
            )
        )
        sc1.writer.ingest_frames(
            [f_flat],
            config=IngestConfig(
                clock_id="evidencescene-clock",
                observation_ns=1_100_000,
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_flat["cup"], entity_id_hint="cup")],
        )
        st1 = sc1.queries.entities().entity_states_3d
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
        sc1b.writer.ingest_frames(
            [f_flat],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc1b.writer.upsert_receptacle(
            ReceptacleSpec(
                "blue_towel",
                mode="surface",
                bounds_xy_m=(0.16, 0.36, -0.10, 0.10),
                floor_z_m=0.005,
                rim_z_m=0.005,
                support_plane_z_m=0.0,
                wall_peel_m=0.0,
            )
        )
        sc1b.writer.ingest_frames(
            [f_flat],
            config=IngestConfig(
                clock_id="evidencescene-clock",
                observation_ns=1_200_000,
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_flat["cup"], entity_id_hint="cup"),
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_flat["blue_towel"], entity_id_hint="blue_towel"),
            ],
        )
        st1b = sc1b.queries.entities().entity_states_3d
        assert [st for st in st1b.values() if st["is_residual"] and st["support_zone"] == "table"] == []
        res_rec_1b = [st for st in st1b.values() if st["is_residual"] and st["support_zone"] == "blue_towel"]
        assert len(res_rec_1b) == 1, st1b
        assert _box_iou(res_rec_1b[0]["projected_bboxes_by_cam"]["overhead"], gt_eg_box) >= 0.40

        # Case 2: Empty walled container -> container walls (within wall_peel_m) are NEVER emitted as residuals!
        sc2 = client.open_scene("es2zy_empty_walled_bin")
        sc2.writer.ingest_frames(
            [f_bin_empty],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc2.writer.upsert_receptacle(
            ReceptacleSpec(
                "blue_bin",
                mode="container",
                bounds_xy_m=(b_x0, b_x1, b_y0, b_y1),
                floor_z_m=0.003,
                rim_z_m=0.080,
                support_plane_z_m=0.0,
                wall_peel_m=0.022,
            )
        )
        sc2.writer.ingest_frames(
            [f_bin_empty],
            config=IngestConfig(
                clock_id="evidencescene-clock",
                observation_ns=2_100_000,
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_bin_empty["blue_bin"], entity_id_hint="blue_bin")],
        )
        st2 = sc2.queries.entities().entity_states_3d
        all_res_2 = [st for st in st2.values() if st["is_residual"]]
        assert len(all_res_2) == 0, f"Container walls must NEVER be emitted as residuals, got {all_res_2}"

        # Case 3: Walled bin (masked) containing 1 unmasked interior item + 1 unmasked tabletop item -> both zones tagged cleanly!
        sc3 = client.open_scene("es2zy_bin_and_table_residuals")
        sc3.writer.ingest_frames(
            [f_bin_both],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc3.writer.upsert_receptacle(
            ReceptacleSpec(
                "blue_bin",
                mode="container",
                bounds_xy_m=(b_x0, b_x1, b_y0, b_y1),
                floor_z_m=0.003,
                rim_z_m=0.080,
                support_plane_z_m=0.0,
                wall_peel_m=0.022,
            )
        )
        sc3.writer.ingest_frames(
            [f_bin_both],
            config=IngestConfig(
                clock_id="evidencescene-clock",
                observation_ns=3_100_000,
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_bin_both["blue_bin"], entity_id_hint="blue_bin")],
        )
        st3 = sc3.queries.entities().entity_states_3d
        res_tbl_3 = [st for st in st3.values() if st["is_residual"] and st["support_zone"] == "table"]
        res_bin_3 = [st for st in st3.values() if st["is_residual"] and st["support_zone"] == "blue_bin"]
        assert len(res_tbl_3) == 1, f"Expected 1 bare-table residual, got {res_tbl_3}"
        assert len(res_bin_3) == 1, f"Expected 1 interior bin residual (and 0 wall residuals), got {res_bin_3}"
        assert "overhead" in res_tbl_3[0]["projected_bboxes_by_cam"]
        assert "overhead" in res_bin_3[0]["projected_bboxes_by_cam"]
    finally:
        client.close()



# --- Consolidated from test_v46_drop_slots_receptacle_footprint_and_thin_residuals.py ---

def _v46_drop_slots_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _render_scene_boxes_and_obbs(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    rot_boxes: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, tuple[int, int, int], str]] = (),
    width: int = 260,
    height: int = 210,
    fx: float = 310.0,
    fy: float = 310.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer supporting axis-aligned boxes and yaw-rotated OBBs.

    Each entry in ``rot_boxes`` is ``((cx, cy), (hx, hy), (z0, z1), yaw_rad, rgb, tag)``.
    """
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v46_drop_slots_look_at(cam_pos, target)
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
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    for (bcx, bcy), (hx, hy), (z0, z1), yaw_rad, col, tag in rot_boxes:
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        # Transform ray origin and direction into box local frame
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
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= 4.0), t_best, 0.0).reshape(height, width).astype(np.float32)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=0.03,
        max_depth_m=4.0,
        mount="head",
        observation_ns=observation_ns,
    )
    return frame, masks


def test_v46_es_a7c_thin_zone_b_residuals_and_kdtree_diagonal_neighbor_subtraction() -> None:
    """es-a7c: surface 4-7 mm flat spoon beside a 45°-diagonal masked carrot on a flat plate (zero AABB erasure)."""
    # Exact split3 ep=2 scenario:
    # Flat plate at z=0.015; 45°-diagonal 16 cm carrot (masked) + parallel 5.5 mm thin spoon 3.2 cm away (unmasked,
    # squarely inside the diagonal carrot's axis-aligned AABB!).
    plate = ((0.12, 0.36, -0.12, 0.12, 0.0, 0.015), (232, 234, 238), "plate")
    yaw = math.radians(45.0)
    # Carrot centered at (0.22, 0.015), 16 cm long x 2.0 cm wide x 2.4 cm tall
    carrot = ((0.220, 0.015), (0.080, 0.010), (0.015, 0.039), yaw, (235, 118, 35), "carrot")
    # Perpendicular unit vector to 45 deg is (sin45, -cos45) = (0.707, -0.707); offset 3.4 cm -> (0.244, -0.009)
    spoon_ctr = (0.220 + 0.034 * math.sin(yaw), 0.015 - 0.034 * math.cos(yaw))
    # Spoon: 13 cm long x 1.8 cm wide x ONLY 5.5 mm tall (z=0.015..0.0205) — strictly inside carrot's AABB!
    spoon = (spoon_ctr, (0.065, 0.009), (0.015, 0.0205), yaw, (180, 184, 192), "spoon")

    f_plate_items, m_items = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.08, 0.65),
        target=(0.24, 0.0, 0.016),
        boxes=[plate],
        rot_boxes=[carrot, spoon],
        width=280,
        height=220,
        fx=340.0,
        fy=340.0,
        observation_ns=1_000_000,
    )
    f_plate_empty, m_empty = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.08, 0.65),
        target=(0.24, 0.0, 0.016),
        boxes=[plate],
        width=280,
        height=220,
        fx=340.0,
        fy=340.0,
        observation_ns=2_000_000,
    )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        sc = client.open_scene("v46_a7c_diagonal_spoon")
        sc.writer.ingest_frames(
            [f_plate_items],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc.writer.upsert_receptacle(
            ReceptacleSpec(
                "plate",
                mode="surface",
                bounds_xy_m=(0.12, 0.36, -0.12, 0.12),
                floor_z_m=0.015,
                rim_z_m=0.015,
                support_plane_z_m=0.0,
                wall_peel_m=0.0,
            )
        )
        # Mask ONLY the diagonal carrot + plate (spoon is completely unmasked!)
        sc.writer.ingest_frames(
            [f_plate_items],
            config=IngestConfig(
                clock_id="evidencescene-clock",
                observation_ns=1_100_000,
                stride=1,
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["carrot"], entity_id_hint="carrot"),
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["plate"], entity_id_hint="plate"),
            ],
        )
        states = sc.queries.entities().entity_states_3d
        assert "carrot" in states
        plate_residuals = [st for st in states.values() if st["is_residual"] and st["support_zone"] == "plate"]
        assert len(plate_residuals) == 1, f"Expected thin 5.5 mm spoon residual on plate beside diagonal carrot, got {states}"
        sp_st = plate_residuals[0]
        sp_c = sp_st["obb"]["center_xyz_m"]
        err_xy = math.hypot(sp_c[0] - spoon_ctr[0], sp_c[1] - spoon_ctr[1])
        assert err_xy <= 0.020, f"Residual centroid drifted from true spoon {spoon_ctr}: {sp_c} (err={err_xy:.4f}m)"
        assert "rgbd_residual_unmasked" in sp_st["provenance_sources"]
        assert sp_st["metrics"]["support_zone"] == "plate"

        # Explicit internal knob receptacle_residual_min_height_m=0.010 filters out the 5.5 mm spoon cleanly
        sc_hi = client.open_scene("v46_a7c_high_thr")
        sc_hi.writer.ingest_frames(
            [f_plate_items],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc_hi.writer.upsert_receptacle(
            ReceptacleSpec(
                "plate",
                mode="surface",
                bounds_xy_m=(0.12, 0.36, -0.12, 0.12),
                floor_z_m=0.015,
                rim_z_m=0.015,
                support_plane_z_m=0.0,
                wall_peel_m=0.0,
            )
        )
        svc.get_runtime(sc_hi.scene_id).ingest_frames(
            [f_plate_items],
            clock_id="evidencescene-clock",
            observation_ns=1_200_000,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            receptacle_residual_min_height_m=0.010,
            mask_hints=[
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["carrot"], entity_id_hint="carrot"),
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["plate"], entity_id_hint="plate"),
            ],
        )
        st_hi = sc_hi.queries.entities().entity_states_3d
        assert [st for st in st_hi.values() if st["is_residual"] and st["support_zone"] == "plate"] == []

        # Negative control: empty plate produces 0 false residuals under default 4.5 mm surface threshold
        sc_e = client.open_scene("v46_a7c_empty_plate")
        sc_e.writer.ingest_frames(
            [f_plate_empty],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc_e.writer.upsert_receptacle(
            ReceptacleSpec(
                "plate",
                mode="surface",
                bounds_xy_m=(0.12, 0.36, -0.12, 0.12),
                floor_z_m=0.015,
                rim_z_m=0.015,
                support_plane_z_m=0.0,
                wall_peel_m=0.0,
            )
        )
        sc_e.writer.ingest_frames(
            [f_plate_empty],
            config=IngestConfig(
                clock_id="evidencescene-clock",
                observation_ns=2_100_000,
                stride=1,
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_empty["plate"], entity_id_hint="plate")],
        )
        st_e = sc_e.queries.entities().entity_states_3d
        assert [st for st in st_e.values() if st["is_residual"]] == [], st_e
    finally:
        client.close()



# --- Consolidated from test_v47_lru_eviction_revolute_and_swept_clearance.py ---

def _v47_lru_eviction_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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
    T = _v47_lru_eviction_look_at(cam_pos, target)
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
            config=IngestConfig(
                stride=2,
                enable_entity_graph=True,
                enable_tracking=True,
                enable_clearance_field=False,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ys_b, xs_b = np.nonzero(m0["bowl"])
        scene.writer.bind_entity("bowl", camera_id="head", pixel_uv=(int(np.median(xs_b)), int(np.median(ys_b))))
        scene.writer.update_entity(
            "held_mug",
            LifecycleUpdate(
                world_xyz_m=(0.20, -0.15, 0.30),
                state="held_by_effector",
                effector_id="right_arm",
                reason="grasped_at_station_0",
            ),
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
                config=IngestConfig(
                    stride=1,
                    enable_entity_graph=True,
                    enable_tracking=True,
                    enable_clearance_field=False,
                ),
                robot_state=RobotState(base_pose_xyyaw=(sx, -0.40, 0.0)),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            ev_cnt = int(res.evicted_auto_entity_count)
            total_evicted += ev_cnt
            assert res.volumetric_graph is not None
            assert ev_cnt == int(res.volumetric_graph["evicted_auto_entity_count"])
            if st_idx == 85:
                st_map = scene.queries.entities().entity_states_3d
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
        assert "bowl" in rt._store.bound_entities
        assert len(last_station_visible_ids) >= 4
        for active_eid in last_station_visible_ids:
            assert active_eid in snap.entity_states_3d
        # Earliest stale transient auto-clusters were deterministically LRU-evicted
        assert "obj_1" not in snap.entity_states_3d and "obj_1" not in snap.entity_lifecycles

        # Also exercise track_step (full and fast=True) at full 256-entity capacity (never SceneCapacityError)
        ts_res = scene.writer.track_step([f_st], config=TrackConfig(observation_ns=90_000_000))
        assert "evicted_auto_entity_count" in ts_res.metrics
        tsf_res = scene.writer.track_step([f_st], config=TrackConfig(fast=True, observation_ns=91_000_000))
        assert "evicted_auto_entity_count" in tsf_res.metrics
        snap_after_ts = rt.snapshot()
        assert len(snap_after_ts.entity_states_3d) <= 256
        assert len(snap_after_ts.entity_lifecycles) <= 256
        assert "held_mug" in snap_after_ts.entity_lifecycles
        assert "bowl" in rt._store.bound_entities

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



# --- Consolidated from test_v4110_sam3_anti_split_and_rim_comfort.py ---

def _v4110_sam3_anti_look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - c
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.99:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-9)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = c
    return T


def _render_boxes_and_bowls(
    camera_id: str,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]] = (),
    elliptical_bowls: list[dict[str, Any]] = (),
    width: int = 160,
    height: int = 120,
    fov_deg: float = 55.0,
    table_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast tabletop, axis-aligned/yawed boxes, and hollow elliptical bowls with per-object 2D masks."""
    f = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    K = np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _v4110_sam3_anti_look_at_opencv(cam_pos, target)
    R_wc = T_wc[:3, :3]
    o = T_wc[:3, 3]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64) + 0.5, np.arange(height, dtype=np.float64) + 0.5)
    d_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
    d_w = d_cam @ R_wc.T  # ray parameterization: p(t) = o + t * d_w, where t == optical z_cam!

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    label_id = np.full((height, width), -1, dtype=np.int32)

    # Intersect tabletop plane z = table_z
    dz = d_w[..., 2]
    hit_tbl = dz < -1e-6
    t_tbl = np.where(hit_tbl, (table_z - o[2]) / np.where(hit_tbl, dz, -1.0), np.inf)
    valid_tbl = hit_tbl & (t_tbl > 0.05) & (t_tbl < depth)
    depth[valid_tbl] = t_tbl[valid_tbl]
    rgb[valid_tbl] = (205, 200, 192)

    names: list[str] = []

    # Solid axis-aligned / yawed boxes
    for box in boxes:
        oid = len(names)
        names.append(str(box["name"]))
        cx, cy, cz = box["center"]
        sx, sy, sz = box["extents"]
        yaw = math.radians(float(box.get("yaw_deg", 0.0)))
        c_y, s_y = math.cos(-yaw), math.sin(-yaw)
        R_inv = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        o_loc = R_inv @ (o - np.array([cx, cy, cz], dtype=np.float64))
        d_loc = d_w @ R_inv.T
        half = np.array([0.5 * sx, 0.5 * sy, 0.5 * sz], dtype=np.float64)
        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), 1e12)
        t0 = (-half - o_loc) * inv_d
        t1 = (half - o_loc) * inv_d
        t_enter = np.max(np.minimum(t0, t1), axis=-1)
        t_exit = np.min(np.maximum(t0, t1), axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter < depth)
        t_hit = np.where(t_enter > 0.05, t_enter, t_exit)
        hit &= (t_hit > 0.05) & (t_hit < depth)
        depth[hit] = t_hit[hit]
        rgb[hit] = tuple(int(v) for v in box.get("color", (160, 120, 90)))
        label_id[hit] = oid

    # Hollow elliptical bowls (outer wall + floor + inner cavity)
    for bowl in elliptical_bowls:
        oid = len(names)
        names.append(str(bowl["name"]))
        bx, by = float(bowl["cx"]), float(bowl["cy"])
        rx, ry = float(bowl["rx"]), float(bowl["ry"])
        wall_t = float(bowl["wall_t"])
        z0, z1 = float(bowl["z0"]), float(bowl["z1"])
        floor_z = z0 + min(0.012, 0.25 * (z1 - z0))
        color = tuple(int(v) for v in bowl.get("color", (210, 195, 175)))
        rx_in = max(0.01, rx - wall_t)
        ry_in = max(0.01, ry - wall_t)

        # Sample dense ray march near the bowl AABB for crisp rim + inner wall + floor geometry
        t_lo = max(0.05, float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) - max(rx, ry, z1 - z0) - 0.15)
        t_hi = float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) + max(rx, ry, z1 - z0) + 0.15
        # Intersect outer box first to restrict work
        o_b = o - np.array([bx, by, 0.5 * (z0 + z1)])
        half_b = np.array([rx + 0.005, ry + 0.005, 0.5 * (z1 - z0) + 0.005])
        inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1.0), 1e12)
        tb0 = (-half_b - o_b) * inv_d
        tb1 = (half_b - o_b) * inv_d
        te = np.maximum(np.max(np.minimum(tb0, tb1), axis=-1), t_lo)
        tx = np.minimum(np.min(np.maximum(tb0, tb1), axis=-1), t_hi)
        cand = tx > te
        ys_c, xs_c = np.nonzero(cand)
        if len(ys_c) > 0:
            n_steps = 96
            ts_grid = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)[None, :]
            te_c = te[ys_c, xs_c][:, None]
            tx_c = tx[ys_c, xs_c][:, None]
            t_s = te_c + ts_grid * (tx_c - te_c)
            dc = d_w[ys_c, xs_c]
            px = o[0] + t_s * dc[:, 0:1] - bx
            py = o[1] + t_s * dc[:, 1:2] - by
            pz = o[2] + t_s * dc[:, 2:3]
            in_outer = ((px / rx) ** 2 + (py / ry) ** 2 <= 1.0) & (pz >= z0) & (pz <= z1)
            in_cavity = ((px / rx_in) ** 2 + (py / ry_in) ** 2 < 1.0) & (pz > floor_z)
            solid = in_outer & (~in_cavity)
            any_hit = np.any(solid, axis=1)
            if np.any(any_hit):
                first_k = np.argmax(solid[any_hit], axis=1)
                t_best = t_s[any_hit, first_k]
                yy = ys_c[any_hit]
                xx = xs_c[any_hit]
                closer = t_best < depth[yy, xx]
                yy, xx, t_best = yy[closer], xx[closer], t_best[closer]
                depth[yy, xx] = t_best
                rgb[yy, xx] = color
                label_id[yy, xx] = oid

    depth_f32 = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
    masks = {name: (label_id == idx) for idx, name in enumerate(names)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_f32,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        sensor_clock_id="sim",
        observation_ns=observation_ns,
    )
    return frame, masks


def test_v4110_es_86v_two_tone_utensil_anti_split_annotate_merge_off() -> None:
    """Default anti_split_3d='annotate' surfaces honest 3D continuity evidence; explicit 'merge' merges."""
    # Wooden handle (-0.075..0.000) + silver bowl head (0.000..0.065), 1.8 cm tall, zero gap at x=0
    utensil_parts = [
        {"name": "handle", "center": (-0.0375, 0.0, 0.009), "extents": (0.075, 0.018, 0.018), "color": (210, 125, 45)},
        {"name": "bowl_head", "center": (0.0325, 0.0, 0.010), "extents": (0.065, 0.032, 0.020), "color": (195, 200, 210)},
    ]
    f0, m0 = _render_boxes_and_bowls(
        "cam0",
        (0.0, -0.22, 0.42),
        (0.0, 0.0, 0.01),
        boxes=utensil_parts,
        width=200,
        height=150,
    )
    hints = [
        EntityMaskHint2D("cam0", mask_bool_hw=m0["handle"], entity_id_hint="carrot", source_id="sam3", confidence=0.738),
        EntityMaskHint2D("cam0", mask_bool_hw=m0["bowl_head"], entity_id_hint="spoon", source_id="sam3", confidence=0.531),
    ]

    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        # 1. Default anti_split_3d="annotate": never silently merges; surfaces honest 3D seam evidence!
        sc_def = client.open_scene("es_86v_default_annotate")
        res_def = sc_def.writer.ingest_frames(
            [f0],
            config=IngestConfig(stride=1, entity_graph_mode="hybrid"),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=hints,
        )
        assert res_def.volumetric_graph is not None
        assert res_def.volumetric_graph["anti_split_3d"] == "annotate"
        assert res_def.volumetric_graph["anti_split_merges"] == 0
        assert res_def.volumetric_graph["label_ambiguity_entities"] == 2
        ents_def = sc_def.queries.snapshot().entity_states_3d
        assert set(ents_def.keys()) == {"carrot", "spoon"}
        for eid, peer in (("carrot", "spoon"), ("spoon", "carrot")):
            em = ents_def[eid]["metrics"]
            assert em["label_ambiguity"] is True
            assert em["anti_split_merged"] is False
            assert peer in em["physical_continuity_peers"]
            assert 0.0 <= em["seam_gap_m"] <= 0.010
            assert 0.0 <= em["seam_dz_m"] <= 0.010
            assert "overlap_iomin" in em

        # 2. Explicit internal knob anti_split_3d="merge": fuses pure-3D-continuous body into ONE entity!
        sc_m = client.open_scene("es_86v_merge")
        res_m = svc.get_runtime(sc_m.scene_id).ingest_frames(
            [f0],
            plane_hint=PlaneHint.horizontal(0.0),
            stride=1,
            entity_graph_mode="hybrid",
            anti_split_3d="merge",
            mask_hints=hints,
        )
        assert res_m["volumetric_graph"] is not None
        assert res_m["volumetric_graph"]["anti_split_3d"] == "merge"
        assert res_m["volumetric_graph"]["anti_split_merges"] == 1
        assert res_m["volumetric_graph"]["label_ambiguity_entities"] == 1
        ents_m = sc_m.queries.snapshot().entity_states_3d
        assert len(ents_m) == 1, ents_m.keys()
        only_ent = next(iter(ents_m.values()))
        assert max(only_ent["obb"]["extents_xyz_m"]) >= 0.115
        assert only_ent["metrics"]["label_ambiguity"] is True
        assert only_ent["metrics"]["anti_split_merged"] is True
        assert set(only_ent["metrics"]["merged_entity_id_hints"]) == {"carrot", "spoon"}
        assert "overlap_iomin" in only_ent["metrics"]
        assert "anti_split_3d_merged" in only_ent["provenance_sources"]

        # 3. Internal knob anti_split_3d="off": keeps 2 entities without label_ambiguity
        sc_off = client.open_scene("es_86v_off")
        svc.get_runtime(sc_off.scene_id).ingest_frames(
            [f0],
            plane_hint=PlaneHint.horizontal(0.0),
            stride=1,
            anti_split_3d="off",
            mask_hints=hints,
        )
        ents_off = sc_off.queries.snapshot().entity_states_3d
        assert set(ents_off.keys()) == {"carrot", "spoon"}
        assert not ents_off["carrot"]["metrics"].get("label_ambiguity", False)
    finally:
        client.close()


def test_v4110_es_86v_bulky_separated_stacked_and_contained_guards() -> None:
    """Default annotate keeps touching blocks separate with seam metrics; merge never fuses gapped/stacked/contained."""
    # 1. Bulky zero-gap touching blocks: default "annotate" preserves both + seam metrics; explicit "merge" fuses
    bulky = [
        {"name": "block_a", "center": (-0.04, 0.0, 0.035), "extents": (0.08, 0.06, 0.07), "color": (210, 60, 50)},
        {"name": "block_b", "center": (0.04, 0.0, 0.035), "extents": (0.08, 0.045, 0.07), "color": (45, 190, 75)},
    ]
    fb, mb = _render_boxes_and_bowls("c0", (-0.05, -0.32, 0.58), (0.0, 0.0, 0.035), boxes=bulky)
    bhints = [
        EntityMaskHint2D("c0", mask_bool_hw=mb["block_a"], entity_id_hint="block_a"),
        EntityMaskHint2D("c0", mask_bool_hw=mb["block_b"], entity_id_hint="block_b"),
    ]
    rt_ann = EvidenceSceneRuntime("world")
    rt_ann.ingest_frames([fb], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=bhints)
    st_ann = rt_ann.snapshot().entity_states_3d
    assert set(st_ann.keys()) == {"block_a", "block_b"}
    assert st_ann["block_a"].metrics.get("label_ambiguity") is True
    assert "block_b" in st_ann["block_a"].metrics.get("physical_continuity_peers", [])
    assert st_ann["block_a"].metrics.get("seam_gap_m", 1.0) <= 0.010

    rt_merge = EvidenceSceneRuntime("world")
    rt_merge.ingest_frames([fb], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=bhints, anti_split_3d="merge")
    st_merge = rt_merge.snapshot().entity_states_3d
    assert len(st_merge) == 1
    only_m = next(iter(st_merge.values()))
    assert only_m.metrics.get("anti_split_merged") is True
    assert set(only_m.metrics.get("merged_entity_id_hints", ())) == {"block_a", "block_b"}

    # 2. Genuinely separated utensils (2.5 cm air gap): NEVER merged even under "merge"
    sep_spoons = [
        {"name": "s1", "center": (-0.05, 0.0, 0.009), "extents": (0.075, 0.020, 0.018), "color": (210, 125, 45)},
        {"name": "s2", "center": (0.05, 0.0, 0.009), "extents": (0.075, 0.020, 0.018), "color": (195, 200, 210)},
    ]
    fs, ms = _render_boxes_and_bowls("c0", (0.0, -0.22, 0.42), (0.0, 0.0, 0.01), boxes=sep_spoons)
    shints = [
        EntityMaskHint2D("c0", mask_bool_hw=ms["s1"], entity_id_hint="s1"),
        EntityMaskHint2D("c0", mask_bool_hw=ms["s2"], entity_id_hint="s2"),
    ]
    rt_sep = EvidenceSceneRuntime("world")
    rt_sep.ingest_frames([fs], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=shints, anti_split_3d="merge")
    st_sep = rt_sep.snapshot().entity_states_3d
    assert set(st_sep.keys()) == {"s1", "s2"}
    assert not st_sep["s1"].metrics.get("label_ambiguity", False)

    # 3. Vertically stacked blocks: NEVER merged even under "merge"
    stacked = [
        {"name": "base", "center": (0.0, 0.0, 0.025), "extents": (0.08, 0.08, 0.05), "color": (180, 90, 60)},
        {"name": "top_blk", "center": (0.0, 0.0, 0.070), "extents": (0.04, 0.04, 0.04), "color": (50, 160, 210)},
    ]
    fst, mst = _render_boxes_and_bowls("c0", (0.0, -0.30, 0.45), (0.0, 0.0, 0.04), boxes=stacked)
    st_hints = [
        EntityMaskHint2D("c0", mask_bool_hw=mst["base"], entity_id_hint="base"),
        EntityMaskHint2D("c0", mask_bool_hw=mst["top_blk"], entity_id_hint="top_blk"),
    ]
    rt_st = EvidenceSceneRuntime("world")
    rt_st.ingest_frames([fst], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=st_hints, anti_split_3d="merge")
    assert set(rt_st.snapshot().entity_states_3d.keys()) == {"base", "top_blk"}

    # 4. Cube inside hollow bowl: NEVER merged even under "merge"
    bowl_spec = {"name": "bowl", "cx": 0.0, "cy": 0.0, "rx": 0.09, "ry": 0.09, "wall_t": 0.012, "z0": 0.0, "z1": 0.065}
    cube_in = {"name": "cube", "center": (0.0, 0.0, 0.028), "extents": (0.036, 0.036, 0.032), "color": (210, 50, 45)}
    fc, mc = _render_boxes_and_bowls("c0", (0.0, -0.18, 0.55), (0.0, 0.0, 0.03), boxes=[cube_in], elliptical_bowls=[bowl_spec])
    chints = [
        EntityMaskHint2D("c0", mask_bool_hw=mc["bowl"], entity_id_hint="bowl"),
        EntityMaskHint2D("c0", mask_bool_hw=mc["cube"], entity_id_hint="cube"),
    ]
    rt_c = EvidenceSceneRuntime("world")
    rt_c.ingest_frames([fc], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=chints, anti_split_3d="merge")
    assert set(rt_c.snapshot().entity_states_3d.keys()) == {"bowl", "cube"}



# --- Consolidated from test_v4_phase2_quality.py ---

def _v4_phase2_quality_look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    T[:3, 3] = c
    return T


def _render_opencv(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    obbs: list[tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray, tuple[int, int, int]]] = (),
    hollow_rims: list[tuple[tuple[float, float, float], float, float, float, tuple[int, int, int]]] = (),
    width: int = 240,
    height: int = 180,
    fx: float = 210.0,
    fy: float = 210.0,
    plane_z: float | None = 0.0,
    plane_rgb: tuple[int, int, int] = (160, 160, 165),
    exclude_mask: np.ndarray | None = None,
) -> tuple[RGBDFrameInput, list[np.ndarray]]:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v4_phase2_quality_look_at_opencv(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    o_w = T[:3, 3]
    n_rays = len(dirs_w)

    best_t = np.full((n_rays,), np.inf, dtype=np.float64)
    best_rgb = np.full((n_rays, 3), plane_rgb, dtype=np.uint8)
    best_owner = np.full((n_rays,), -1, dtype=np.int32)

    def _update(t_hit: np.ndarray, valid: np.ndarray, col: tuple[int, int, int], owner: int) -> None:
        better = valid & (t_hit > 0.03) & (t_hit < best_t) & (t_hit < 5.0)
        if np.any(better):
            best_t[better] = t_hit[better]
            best_rgb[better] = np.asarray(col, dtype=np.uint8)
            best_owner[better] = owner

    if plane_z is not None:
        dz = dirs_w[:, 2]
        ok = np.abs(dz) > 1e-8
        t_p = np.where(ok, (float(plane_z) - o_w[2]) / np.where(ok, dz, 1.0), np.inf)
        _update(t_p, ok & (t_p > 0.03), plane_rgb, -1)

    def _box_hits(o_l: np.ndarray, d_l: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inv_d = np.where(np.abs(d_l) > 1e-12, 1.0 / np.where(np.abs(d_l) > 1e-12, d_l, 1.0), np.inf)
        t0 = (bmin[None, :] - o_l[None, :]) * inv_d
        t1 = (bmax[None, :] - o_l[None, :]) * inv_d
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)
        par = np.abs(d_l) <= 1e-12
        out_p = par & ((o_l[None, :] < bmin[None, :]) | (o_l[None, :] > bmax[None, :]))
        tmin = np.where(par, -np.inf, tmin)
        tmax = np.where(par, np.inf, tmax)
        t_enter = np.max(tmin, axis=1)
        t_exit = np.min(tmax, axis=1)
        hit = (~np.any(out_p, axis=1)) & (t_exit >= np.maximum(t_enter, 0.03))
        t_hit = np.where(t_enter > 0.03, t_enter, t_exit)
        return t_hit, hit

    for idx, ((x0, x1, y0, y1, z0, z1), col) in enumerate(boxes):
        th, h = _box_hits(o_w, dirs_w, np.array([x0, y0, z0], dtype=np.float64), np.array([x1, y1, z1], dtype=np.float64))
        _update(th, h, col, idx)

    for idx, (c_xyz, h_xyz, R_o, col) in enumerate(obbs):
        c = np.asarray(c_xyz, dtype=np.float64)
        hh = np.asarray(h_xyz, dtype=np.float64)
        R = np.asarray(R_o, dtype=np.float64)
        th, h = _box_hits(R.T @ (o_w - c), dirs_w @ R, -hh, hh)
        _update(th, h, col, len(boxes) + idx)

    for idx, (bc_t, r_out, r_in, h_m, col) in enumerate(hollow_rims):
        bc = np.asarray(bc_t, dtype=np.float64)
        z_top = bc[2] + float(h_m)
        z_bot = bc[2]
        oid = len(boxes) + len(obbs) + idx
        dz = dirs_w[:, 2]
        ok_top = np.abs(dz) > 1e-9
        t_top = np.where(ok_top, (z_top - o_w[2]) / np.where(ok_top, dz, 1.0), np.inf)
        pt_top = o_w[None, :] + t_top[:, None] * dirs_w
        r_top = np.hypot(pt_top[:, 0] - bc[0], pt_top[:, 1] - bc[1])
        _update(t_top, ok_top & (t_top > 0.03) & (r_top >= r_in) & (r_top <= r_out), col, oid)
        oc_xy = o_w[:2] - bc[:2]
        d_xy = dirs_w[:, :2]
        A = d_xy[:, 0] ** 2 + d_xy[:, 1] ** 2
        B = 2.0 * (d_xy[:, 0] * oc_xy[0] + d_xy[:, 1] * oc_xy[1])
        for rr in (r_out, r_in):
            C = float(oc_xy[0] ** 2 + oc_xy[1] ** 2) - float(rr) ** 2
            disc = B * B - 4.0 * A * C
            ok = (disc >= 0.0) & (A > 1e-12)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sgn in (-1.0, 1.0):
                tc = np.where(ok, (-B + sgn * sq) / np.where(ok, 2.0 * A, 1.0), np.inf)
                zh = o_w[2] + tc * dirs_w[:, 2]
                _update(tc, ok & (tc > 0.03) & (zh >= z_bot) & (zh <= z_top), col, oid)

    depth_hw = np.where(np.isfinite(best_t), best_t, 0.0).reshape(height, width).astype(np.float32)
    rgb_hw = best_rgb.reshape(height, width, 3)
    owner_hw = best_owner.reshape(height, width)
    n_objs = len(boxes) + len(obbs) + len(hollow_rims)
    masks = [(owner_hw == i) for i in range(n_objs)]
    frame = RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb_hw,
        depth_m=depth_hw,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        exclude_mask=exclude_mask,
    )
    return frame, masks


def test_wave1a_oblique_240x180_clustering_hybrid_residual_and_roi_clipping() -> None:
    """Wave 1A: oblique 12 cm cube stays 1 entity, hybrid recovers unmasked objects, roi_bounds_m clips far wall."""
    # Oblique camera at low elevation where vertical scanline spacing on flat cube top > 14 mm at stride=2!
    cube_a = ((-0.06, 0.06, -0.06, 0.06, 0.0, 0.12), (210, 60, 50))
    cube_b = ((0.11, 0.19, -0.04, 0.04, 0.0, 0.08), (45, 165, 90))
    far_wall = ((-0.60, 0.60, 0.85, 0.95, 0.0, 0.50), (140, 140, 150))

    # 1. Single 12x12x12 cm cube at oblique 240x180 -> MUST remain 1 single cluster (no scanline slicing!)
    f_one, _ = _render_opencv(
        "oblique",
        cam_pos=(0.0, -0.78, 0.34),
        target=(0.0, 0.0, 0.06),
        boxes=[cube_a],
        width=240,
        height=180,
        fx=185.0,
        fy=185.0,
    )
    rt1 = EvidenceSceneRuntime(frame_id="world")
    rt1.ingest_frames(
        [f_one],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        stride=2,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    st1 = rt1.get_entity_states()["entity_states_3d"]
    assert len(st1) == 1, f"Oblique 12 cm cube over-segmented into {len(st1)} entities: {st1}"
    ext = sorted(next(iter(st1.values()))["obb"]["extents_xyz_m"])
    assert ext[-1] >= 0.095, f"Expected full cube span >= 9.5 cm, got {ext}"

    # 2. Two cubes + far wall: roi_bounds_m clips far wall AND keeps both cubes cleanly separated!
    f_two, masks_two = _render_opencv(
        "oblique",
        cam_pos=(0.02, -0.78, 0.42),
        target=(0.04, 0.05, 0.06),
        boxes=[cube_a, cube_b, far_wall],
        width=240,
        height=180,
        fx=185.0,
        fy=185.0,
    )
    roi = ((-0.35, 0.35), (-0.35, 0.35), (-0.02, 0.35))
    rt2 = EvidenceSceneRuntime(frame_id="world")
    rt2.ingest_frames(
        [f_two],
        clock_id="clk",
        observation_ns=20_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        roi_bounds_m=roi,
        stride=2,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    st2 = rt2.get_entity_states()["entity_states_3d"]
    assert len(st2) == 2, f"Expected exactly 2 cubes (far wall clipped), got {len(st2)}: {st2}"
    for s in st2.values():
        assert s["obb"]["center_xyz_m"][1] <= 0.35

    # 3. Hybrid mode via SceneClient: mask hint covers ONLY cube_a, cube_b recovered as unmasked residual!
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("hybrid_test")
    mask_a = EntityMaskHint2D(camera_id="oblique", mask_bool_hw=masks_two[0], entity_id_hint="cube_a")
    snap_h = scene.writer.ingest_frames(
        [f_two],
        config=IngestConfig(
            clock_id="clk",
            observation_ns=30_000_000,
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        roi_bounds_m=roi,
        mask_hints=[mask_a],
    )
    assert snap_h.volumetric_graph is not None
    assert snap_h.volumetric_graph["residual_unmasked_entity_count"] >= 1
    assert snap_h.volumetric_graph["roi_clipped"] is True
    ents = scene.queries.entities().entity_states_3d
    assert "cube_a" in ents
    assert len(ents) == 2, ents
    residuals = [v for k, v in ents.items() if k != "cube_a"]
    assert len(residuals) == 1 and "rgbd_residual_unmasked" in residuals[0]["provenance_sources"]


def test_wave2_sparse_stereo_honest_monocular_2d_table_contact() -> None:
    """Wave 2-4: missing stereo depth inside a 2D mask yields honest monocular_2d_table_contact without fake 3D Z."""
    obj = ((0.06, 0.14, -0.04, 0.04, 0.0, 0.08), (210, 80, 60))
    f_raw, masks = _render_opencv(
        "stereo_cam",
        cam_pos=(0.0, -0.58, 0.56),
        target=(0.0, 0.0, 0.04),
        boxes=[obj],
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        plane_z=0.0,
    )
    # Simulate total stereo dropout inside the object's 2D mask (depth = NaN on object pixels!)
    dep_drop = f_raw.depth_m.copy()
    dep_drop[masks[0]] = np.nan
    f_drop = RGBDFrameInput(
        camera_id="stereo_cam",
        rgb_u8=f_raw.rgb_u8,
        depth_m=dep_drop,
        intrinsics_3x3=f_raw.intrinsics_3x3,
        world_from_camera_4x4=f_raw.world_from_camera_4x4,
    )
    hint = EntityMaskHint2D(camera_id="stereo_cam", mask_bool_hw=masks[0], entity_id_hint="glossy_cup")
    rt = EvidenceSceneRuntime(frame_id="world")
    snap = rt.ingest_frames(
        [f_drop],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[hint],
        entity_graph_mode="mask_assisted",
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    # Must NOT fabricate a fake verified 3D OBB in entity_states_3d!
    assert "glossy_cup" not in rt.get_entity_states()["entity_states_3d"]
    egm = snap["volumetric_graph"]
    assert egm["monocular_2d_table_contact_count"] == 1, egm
    mc = egm["monocular_2d_table_contacts"][0]
    assert mc["entity_id_hint"] == "glossy_cup"
    assert mc["observability"] == "monocular_2d_table_contact"
    assert mc["height_z_observed"] is False
    cx, cy, cz = mc["contact_xyz_m"]
    assert abs(cz - 0.0) <= 1e-4
    # Calibrated bottom-edge ray intersection should hit the front base of the object around x~0.10, y~-0.04!
    assert 0.03 <= cx <= 0.17 and -0.10 <= cy <= 0.05, mc



# --- Consolidated from test_cap_physics_contracts.py ---

def test_mask_hint_dedup_retires_prior_anonymous_ghost_and_preserves_tracking():
    """Frame 0 mask-free creates obj_0; Frame 1 mask_hint='carrot' retires obj_0 with zero occluded ghost."""
    _, _, scene = open_in_process_scene("dedup_cross_frame")
    boxes = [
        {"id": "carrot", "bounds": (0.12, 0.24, -0.03, 0.03, 0.0, 0.04), "rgb": (235, 115, 30)},
        {"id": "cube", "bounds": (-0.18, -0.10, -0.04, 0.04, 0.0, 0.07), "rgb": (40, 120, 220)},
    ]
    f0, masks0 = render_box_scene_rgbd(
        camera_id="cam_main",
        cam_pos=(0.0, -0.65, 0.60),
        target=(0.0, 0.0, 0.03),
        boxes=boxes,
        observation_ns=1_000_000_000,
    )
    scene.writer.ingest_frames(
        [f0],
        config=IngestConfig(enable_entity_graph=True, enable_tracking=True, stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    st0 = scene.queries.entities().entity_states_3d
    assert len(st0) == 2
    assert all(eid.startswith("obj_") for eid in st0)

    # Frame 1: provide mask_hint labeling carrot explicitly in hybrid mode
    f1, masks1 = render_box_scene_rgbd(
        camera_id="cam_main",
        cam_pos=(0.0, -0.65, 0.60),
        target=(0.0, 0.0, 0.03),
        boxes=boxes,
        observation_ns=1_100_000_000,
    )
    # Slightly erode carrot mask by 1 px to ALSO stress same-frame residual shadow suppression
    eroded_carrot = ndimage.binary_erosion(masks1["carrot"], iterations=1)
    hint = EntityMaskHint2D(
        camera_id="cam_main",
        mask_bool_hw=eroded_carrot,
        entity_id_hint="carrot",
    )
    scene.writer.ingest_frames(
        [f1],
        config=IngestConfig(
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_tracking=True,
            stride=1,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[hint],
    )
    st1 = scene.queries.entities().entity_states_3d
    assert "carrot" in st1
    assert st1["carrot"]["visibility"] in ("verified", "partial")
    assert st1["carrot"]["promoted_from_residual_id"] in st0
    # Zero duplicate obj_N or res_XXXX sharing carrot's 3D location!
    carrot_c = np.asarray(st1["carrot"]["obb"]["center_xyz_m"], dtype=np.float64)
    for eid, st in st1.items():
        if eid == "carrot":
            continue
        other_c = np.asarray(st["obb"]["center_xyz_m"], dtype=np.float64)
        assert float(np.linalg.norm(other_c - carrot_c)) > 0.12, f"Shadow duplicate survived: {eid} -> {st}"
    # The unmasked second object (cube) MUST still exist cleanly!
    assert len(st1) == 2


def test_clustering_mode_auto_with_mask_hints_defaults_to_hybrid_preserving_unprompted_obstacles() -> None:
    """clustering_mode='auto' + mask_hints defaults to 'hybrid' so unprompted obstacles/receptacles are never blinded."""
    _, _, scene = open_in_process_scene("auto_hybrid_no_blind")
    boxes = [
        {"id": "spoon", "bounds": (-0.16, -0.06, -0.015, 0.015, 0.0, 0.025), "rgb": (210, 175, 55)},
        {"id": "unprompted_obstacle", "bounds": (0.10, 0.18, -0.04, 0.04, 0.0, 0.07), "rgb": (70, 150, 210)},
    ]
    f0, masks0 = render_box_scene_rgbd(
        camera_id="cam_main",
        cam_pos=(0.0, -0.60, 0.62),
        target=(0.0, 0.0, 0.03),
        boxes=boxes,
        observation_ns=1_000_000_000,
    )
    # Default entity_graph_mode="auto" with only a partial mask for "spoon"
    r0 = scene.writer.ingest_frames(
        [f0],
        config=IngestConfig(enable_entity_graph=True, stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="cam_main", mask_bool_hw=masks0["spoon"], entity_id_hint="spoon")],
    )
    assert r0.volumetric_graph is not None and r0.volumetric_graph["mode"] == "hybrid", r0
    st = scene.queries.entities().entity_states_3d
    assert "spoon" in st
    # Unprompted obstacle MUST be surfaced as a tracked residual entity (not blinded!)
    assert len(st) == 2, st
    other_eids = [eid for eid in st if eid != "spoon"]
    other_c = np.asarray(st[other_eids[0]]["obb"]["center_xyz_m"], dtype=np.float64)
    assert abs(other_c[0] - 0.14) < 0.03


def test_anti_split_3d_uses_robust_z_quantiles_for_item_on_flat_plate_with_boundary_bleed() -> None:
    """Mask-boundary depth bleed on a flat plate's z_max must not trigger false label_ambiguity with an item resting on it."""
    from scipy import ndimage

    # Flat plate (16x16 cm, 6 mm tall) + spoon resting on top (13x3 cm, z=6..30 mm)
    boxes = [
        {"id": "plate", "bounds": (-0.08, 0.08, -0.08, 0.08, 0.0, 0.006), "rgb": (215, 215, 220)},
        {"id": "spoon", "bounds": (-0.065, 0.065, -0.015, 0.015, 0.006, 0.030), "rgb": (190, 140, 75)},
    ]
    f0, m0 = render_box_scene_rgbd(
        camera_id="cam_top",
        cam_pos=(0.0, -0.32, 0.56),
        target=(0.0, 0.0, 0.015),
        boxes=boxes,
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=1_000_000_000,
    )
    # Inject ~20 spoon-boundary pixels (z~30 mm) into plate's mask so raw plate.z_max jumps ~24 mm
    # above plate.z_p90 (~6 mm) while overlap_iomin stays small (~0.02-0.08), matching real mask bleed!
    bleed_band = ndimage.binary_dilation(m0["plate"], iterations=1) & m0["spoon"]
    b_ys, b_xs = np.nonzero(bleed_band)
    plate_mask_bleed = m0["plate"].copy()
    plate_mask_bleed[b_ys[::6], b_xs[::6]] = True
    spoon_mask = m0["spoon"]

    # 1. Default anti_split_3d="annotate": ZERO false label_ambiguity on plate or spoon!
    svc_a, _, sc_a = open_in_process_scene("plate_spoon_bleed_ann")
    try:
        sc_a.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=plate_mask_bleed, entity_id_hint="plate"),
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=spoon_mask, entity_id_hint="spoon"),
            ],
        )
        es = sc_a.queries.entities()
        plate_h = es.entity_states_3d["plate"]["height"]
        assert plate_h["z_max_m"] >= 0.025 and plate_h["z_p90_m"] <= 0.008, plate_h
        assert es.ambiguous_entity_ids == (), es
        assert es.entity_states_3d["plate"]["label_ambiguity"] is False
        assert es.entity_states_3d["spoon"]["label_ambiguity"] is False
        assert "plate" in es.entity_states_3d["spoon"]["supported_by"]
    finally:
        svc_a.shutdown()

    # 2. Explicit internal knob anti_split_3d="merge": plate and spoon MUST still stay 2 distinct entities!
    svc_m, _, sc_m = open_in_process_scene("plate_spoon_bleed_merge")
    try:
        svc_m.get_runtime(sc_m.scene_id).ingest_frames(
            [f0.to_calibrated_frame()],
            clock_id="sim",
            observation_ns=1_000_000_000,
            plane_hint=PlaneHint.horizontal(0.0),
            anti_split_3d="merge",
            enable_entity_graph=True,
            stride=1,
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=plate_mask_bleed, entity_id_hint="plate"),
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=spoon_mask, entity_id_hint="spoon"),
            ],
        )
        st_m = sc_m.queries.entities().entity_states_3d
        assert "plate" in st_m and "spoon" in st_m, st_m
    finally:
        svc_m.shutdown()

    # 3. Control: a genuinely over-split two-half spoon on the SAME plate MUST still flag the two halves
    #    as label_ambiguity=True while keeping plate clean (label_ambiguity=False)!
    ys, xs = np.nonzero(spoon_mask)
    x_mid = int(np.median(xs))
    spoon_left = spoon_mask.copy()
    spoon_left[:, x_mid + 2 :] = False
    spoon_right = spoon_mask.copy()
    spoon_right[:, : x_mid - 2] = False
    svc_c, _, sc_c = open_in_process_scene("plate_split_spoon_ctrl")
    try:
        sc_c.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=plate_mask_bleed, entity_id_hint="plate"),
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=spoon_left, entity_id_hint="spoon_l"),
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=spoon_right, entity_id_hint="spoon_r"),
            ],
        )
        es_c = sc_c.queries.entities()
        assert es_c.entity_states_3d["plate"]["label_ambiguity"] is False, es_c.entity_states_3d["plate"]
        assert es_c.entity_states_3d["spoon_l"]["label_ambiguity"] is True, es_c.entity_states_3d["spoon_l"]
        assert es_c.entity_states_3d["spoon_r"]["label_ambiguity"] is True, es_c.entity_states_3d["spoon_r"]
        assert set(es_c.ambiguous_entity_ids) == {"spoon_l", "spoon_r"}
    finally:
        svc_c.shutdown()


def test_open_backdrop_support_plane_fallback_preserves_flat_objects_and_full_depth_tables() -> None:
    """Open-backdrop (NaN table) scenes anchor support_plane_z_m at the bottom contact envelope instead of object-top mode."""
    from dataclasses import replace as _dc_replace

    # Case 1: Foreground-only open-backdrop scene (tabletop pixels are NaN, no PlaneHint):
    # - wide flat cloth/tray top at z=0.028 m (dominates histogram mode!)
    # - tall pot at z=0.002..0.110 m
    # - flat spoon at z=0.002..0.029 m
    # - low robot pedestal link at z=-0.12..-0.01 m (must be excluded by robot_link_capsules_world)
    fg_boxes = [
        {"id": "cloth", "bounds": (-0.22, -0.04, -0.08, 0.08, 0.002, 0.028), "rgb": (170, 145, 110)},
        {"id": "pot", "bounds": (0.04, 0.14, -0.05, 0.05, 0.002, 0.110), "rgb": (70, 110, 185)},
        {"id": "spoon", "bounds": (-0.06, 0.06, 0.08, 0.106, 0.002, 0.029), "rgb": (205, 180, 95)},
        {"id": "robot_base", "bounds": (-0.26, -0.22, 0.08, 0.12, -0.120, -0.010), "rgb": (60, 60, 60)},
    ]
    f_full, m_fg = render_box_scene_rgbd(
        camera_id="cam_open",
        cam_pos=(0.0, -0.45, 0.52),
        target=(0.0, 0.02, 0.03),
        boxes=fg_boxes,
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=1_000_000_000,
    )
    fg_union = m_fg["cloth"] | m_fg["pot"] | m_fg["spoon"] | m_fg["robot_base"]
    depth_open = np.where(fg_union, f_full.depth_m, np.nan).astype(np.float32)
    f_open = _dc_replace(f_full, depth_m=depth_open, far_plane_is_free_space=True)
    robot_base_cap = Capsule3D((-0.24, 0.10, -0.12), (-0.24, 0.10, -0.01), 0.035)

    svc1, _, sc1 = open_in_process_scene("open_backdrop_fg_only")
    try:
        r1 = sc1.writer.ingest_frames(
            [f_open],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            robot_state=RobotState(link_capsules_world=(robot_base_cap,)),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m_fg["cloth"], entity_id_hint="cloth"),
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m_fg["pot"], entity_id_hint="pot"),
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m_fg["spoon"], entity_id_hint="spoon"),
            ],
        )
        sup_z = float(r1.support_plane_z_m)
        assert -0.002 <= sup_z <= 0.008, f"Expected bottom contact envelope ~0.002 m, got {sup_z:.5f} m"
        assert r1.volumetric_graph is not None and r1.volumetric_graph["open_backdrop_support_fallback"] is True

        ents = sc1.queries.entities().entity_states_3d
        assert {"cloth", "pot", "spoon"}.issubset(ents.keys()), ents.keys()
        assert ents["spoon"]["height"]["clearance_above_support_m"] >= -0.002, ents["spoon"]["height"]
        # Pot bottom must NOT be clipped by 2.8 cm!
        assert ents["pot"]["height"]["z_min_m"] <= 0.010, ents["pot"]["height"]
        assert ents["pot"]["height"]["z_max_m"] >= 0.100, ents["pot"]["height"]
    finally:
        svc1.shutdown()

    # Case 2: Open-backdrop scene with a wide 24x16 cm flat mat at z=0.028 m (large enough to form
    # a planar sheet) PLUS pot & spoon resting down at z=0.002 m -> still anchors at z~0.002 m!
    wide_mat_boxes = [
        {"id": "wide_mat", "bounds": (-0.24, 0.00, -0.08, 0.08, 0.022, 0.028), "rgb": (170, 145, 110)},
        {"id": "pot", "bounds": (0.04, 0.16, -0.06, 0.06, 0.002, 0.110), "rgb": (70, 110, 185)},
        {"id": "spoon", "bounds": (-0.06, 0.06, 0.11, 0.14, 0.002, 0.029), "rgb": (205, 180, 95)},
    ]
    f_wm_full, m_wm = render_box_scene_rgbd(
        camera_id="cam_open",
        cam_pos=(0.0, -0.45, 0.52),
        target=(0.0, 0.02, 0.03),
        boxes=wide_mat_boxes,
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=2_000_000_000,
    )
    wm_union = m_wm["wide_mat"] | m_wm["pot"] | m_wm["spoon"]
    depth_wm = np.where(wm_union, f_wm_full.depth_m, np.nan).astype(np.float32)
    f_wm_open = _dc_replace(f_wm_full, depth_m=depth_wm, far_plane_is_free_space=True)

    svc2, _, sc2 = open_in_process_scene("open_backdrop_wide_mat")
    try:
        r2 = sc2.writer.ingest_frames([f_wm_open], config=IngestConfig(enable_entity_graph=True, stride=1))
        assert float(r2.support_plane_z_m) <= 0.012, r2.support_plane_z_m
        assert r2.volumetric_graph is not None and r2.volumetric_graph["open_backdrop_support_fallback"] is True
        assert len(sc2.queries.entities().entity_states_3d) >= 3
    finally:
        svc2.shutdown()

    # Case 3: Full-depth rendered tabletop at z=0.050 m (both far_plane_is_free_space=False and True)
    # MUST keep exact rendered tabletop detection (open_backdrop_support_fallback=False)!
    table_boxes = [
        {"id": "mug", "bounds": (-0.04, 0.04, -0.04, 0.04, 0.050, 0.130), "rgb": (70, 120, 210)},
    ]
    f_tbl, _ = render_box_scene_rgbd(
        camera_id="cam_tbl",
        cam_pos=(0.0, -0.50, 0.62),
        target=(0.0, 0.0, 0.07),
        boxes=table_boxes,
        table_z=0.050,
        width=200,
        height=160,
        fx=230.0,
        fy=230.0,
        observation_ns=3_000_000_000,
    )
    for fp_flag in (False, True):
        svc_t, _, sc_t = open_in_process_scene(f"full_depth_tbl_{fp_flag}")
        try:
            f_use = _dc_replace(f_tbl, far_plane_is_free_space=fp_flag)
            rt_tbl = sc_t.writer.ingest_frames([f_use], config=IngestConfig(enable_entity_graph=True, stride=1))
            assert abs(float(rt_tbl.support_plane_z_m) - 0.050) <= 0.008, rt_tbl.support_plane_z_m
            assert rt_tbl.volumetric_graph is not None and rt_tbl.volumetric_graph["open_backdrop_support_fallback"] is False
        finally:
            svc_t.shutdown()

    # Case 4: Stray negative depth outliers (<=1% at -0.08 m) must not drag the open-backdrop
    # bottom contact envelope negative, and estimate_support_plane_z(..., open_backdrop=True)
    # stays consistent with _detect_support_planes.
    from evidencescene.spatial_relations.geometry import estimate_support_plane_z

    rng = np.random.default_rng(7)
    fg_pts = np.column_stack(
        [
            rng.uniform(-0.12, 0.12, 1000),
            rng.uniform(-0.10, 0.10, 1000),
            np.concatenate([np.full(500, 0.028), rng.uniform(0.002, 0.090, 500)]),
        ]
    )
    stray = np.column_stack([rng.uniform(-0.05, 0.05, 5), rng.uniform(-0.05, 0.05, 5), np.full(5, -0.080)])
    pts_noisy = np.vstack([fg_pts, stray])
    z_est_open = estimate_support_plane_z(pts_noisy, open_backdrop=True)
    z_est_closed = estimate_support_plane_z(pts_noisy, open_backdrop=False)
    assert -0.002 <= z_est_open <= 0.010, f"Outliers dragged open_backdrop support_z to {z_est_open:.5f}"
    assert z_est_closed >= 0.020, f"Closed-scene mode should remain on dominant flat peak, got {z_est_closed:.5f}"


def test_open_backdrop_underside_gap_carving_and_ray_visibility() -> None:
    """Open-backdrop far_plane_free_at carves airborne lifted objects (incl. 2.5-3.6 cm deadband) and ray-visibility without ungrounding solid objects."""
    from dataclasses import replace as _dc_replace
    from evidencescene.volumetric.geometry_ops import _evaluate_obb_ray_visibility, _is_underside_gap_observed_free
    from evidencescene.volumetric.graph_types import CalibratedViewAdapter, OrientedBox3D

    # Case 1a (+4.0 cm lift) & 1b (+3.3 cm lift inside old 0.024..0.036 m deadband):
    # Compact 2.8 cm blue bowl lifted above open-backdrop NaN table beside a grounded cloth!
    for lift_z, tag in ((0.042, "lift_4cm"), (0.035, "lift_3p3cm")):
        boxes = [
            {"id": "cloth", "bounds": (-0.22, -0.04, -0.08, 0.08, 0.002, 0.030), "rgb": (150, 95, 175)},
            {"id": "blue_bowl", "bounds": (0.04, 0.11, -0.04, 0.03, lift_z, lift_z + 0.028), "rgb": (55, 115, 210)},
        ]
        f_full, m_fg = render_box_scene_rgbd(
            camera_id="cam_open",
            cam_pos=(0.0, -0.45, 0.34),
            target=(0.0, 0.0, 0.04),
            boxes=boxes,
            width=220,
            height=180,
            fx=250.0,
            fy=250.0,
            observation_ns=1_000_000_000,
        )
        fg_u = m_fg["cloth"] | m_fg["blue_bowl"]
        f_open = _dc_replace(
            f_full,
            depth_m=np.where(fg_u, f_full.depth_m, np.nan).astype(np.float32),
            far_plane_is_free_space=True,
        )
        svc, _, sc = open_in_process_scene(f"open_backdrop_{tag}")
        try:
            sc.writer.ingest_frames(
                [f_open],
                config=IngestConfig(enable_entity_graph=True, stride=1),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m_fg["cloth"], entity_id_hint="cloth"),
                    EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m_fg["blue_bowl"], entity_id_hint="blue_bowl"),
                ],
            )
            ents = sc.queries.entities().entity_states_3d
            bowl = ents["blue_bowl"]
            # Must NOT be extruded down to table z=0.002 m as a tall stalactite!
            assert float(bowl["obb"]["extents_xyz_m"][2]) <= 0.042, (tag, bowl["obb"], bowl["height"])
            assert float(bowl["obb"]["center_xyz_m"][2]) >= lift_z + 0.004, (tag, bowl["obb"], bowl["height"])
            assert "plane:0" not in (bowl.get("supported_by") or ()), (tag, bowl)
            # Grounded cloth stays properly supported on plane:0!
            assert "plane:0" in (ents["cloth"].get("supported_by") or ()), ents["cloth"]
        finally:
            svc.shutdown()

    # Case 2 (Negative control): Grounded 6 cm solid block viewed steeply from overhead on open-backdrop
    # -> underside rays hit the solid block itself (NOT far_plane_free_at) -> stays grounded & full height!
    steep_boxes = [
        {"id": "low_mat", "bounds": (-0.22, -0.06, -0.06, 0.06, 0.002, 0.014), "rgb": (150, 140, 120)},
        {"id": "solid_blk", "bounds": (0.04, 0.14, -0.05, 0.05, 0.002, 0.064), "rgb": (190, 95, 65)},
    ]
    f_st_full, m_st = render_box_scene_rgbd(
        camera_id="cam_top",
        cam_pos=(0.08, -0.02, 0.72),
        target=(0.08, 0.0, 0.03),
        boxes=steep_boxes,
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=2_000_000_000,
    )
    fg_st = m_st["low_mat"] | m_st["solid_blk"]
    f_st_open = _dc_replace(
        f_st_full,
        depth_m=np.where(fg_st, f_st_full.depth_m, np.nan).astype(np.float32),
        far_plane_is_free_space=True,
    )
    svc2, _, sc2 = open_in_process_scene("open_backdrop_grounded_block")
    try:
        sc2.writer.ingest_frames(
            [f_st_open],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m_st["low_mat"], entity_id_hint="low_mat"),
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m_st["solid_blk"], entity_id_hint="solid_blk"),
            ],
        )
        blk = sc2.queries.entities().entity_states_3d["solid_blk"]
        assert "plane:0" in (blk.get("supported_by") or ()), blk
        # Top-down view sees low_mat top at z=0.014 m and solid_blk top at z=0.064 m -> full 0.050 m height!
        assert float(blk["obb"]["extents_xyz_m"][2]) >= 0.048, blk["obb"]
    finally:
        svc2.shutdown()

    # Case 3 & 4: Direct helper checks — fail-closed when far_plane_is_free_space=False, and
    # _evaluate_obb_ray_visibility reports "observed_free" (not "masked") when object is removed on open backdrop!
    f_rem_full, m_rem = render_box_scene_rgbd(
        camera_id="cam_open",
        cam_pos=(0.0, -0.45, 0.34),
        target=(0.0, 0.0, 0.04),
        boxes=[{"id": "cloth", "bounds": (-0.22, -0.04, -0.08, 0.08, 0.002, 0.030), "rgb": (150, 95, 175)}],
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=3_000_000_000,
    )
    d_rem = np.where(m_rem["cloth"], f_rem_full.depth_m, np.nan).astype(np.float32)
    v_open = CalibratedViewAdapter.from_calibrated_frame(_dc_replace(f_rem_full, depth_m=d_rem, far_plane_is_free_space=True))
    v_closed = CalibratedViewAdapter.from_calibrated_frame(_dc_replace(f_rem_full, depth_m=d_rem, far_plane_is_free_space=False))

    assert _is_underside_gap_observed_free(0.075, -0.005, 0.002, 0.032, [v_open], min_gap_m=0.024) is True
    assert _is_underside_gap_observed_free(0.075, -0.005, 0.002, 0.032, [v_closed], min_gap_m=0.024) is False

    old_bowl_obb = OrientedBox3D(
        center_xyz_m=(0.075, -0.005, 0.020),
        extents_xyz_m=(0.070, 0.070, 0.028),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(1.0, 0.0, 0.0),
        up_alignment_cos=1.0,
    )
    st_open, _ = _evaluate_obb_ray_visibility(old_bowl_obb, [v_open])
    st_closed, _ = _evaluate_obb_ray_visibility(old_bowl_obb, [v_closed])
    assert st_open == "observed_free", st_open
    assert st_closed == "masked", st_closed


def test_reach_envelope_bounded_primary_support_plane_and_ranked_support_planes() -> None:
    """When RobotSpec reach / RobotState effectors are registered, support_plane_z_m prefers reachable work surfaces over a room floor."""
    # Multi-level scene: large room floor at z=0.0 extending behind/around a raised foreground work surface at z=0.85
    # with a small tabletop block resting on top of the counter.
    counter_box = {
        "id": "work_counter",
        "bounds": (0.28, 0.82, -0.34, 0.34, 0.82, 0.85),
        "rgb": (175, 172, 168),
    }
    block_on_counter = {
        "id": "target_block",
        "bounds": (0.48, 0.56, -0.04, 0.04, 0.85, 0.92),
        "rgb": (215, 70, 50),
    }
    # Oblique elevated camera looking across the foreground counter AND seeing wide floor area beyond/around it
    obs_multi, _ = render_box_scene_rgbd(
        camera_id="fixed_cam",
        cam_pos=(-0.25, -0.15, 1.55),
        target=(0.75, 0.05, 0.45),
        boxes=[counter_box, block_on_counter],
        width=240,
        height=180,
        fx=180.0,
        fy=180.0,
        table_z=0.0,
        table_rgb=(130, 132, 138),
        camera_role="fixed_world",
        observation_ns=1_000_000_000,
    )
    frame_multi = obs_multi.to_calibrated_frame()

    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        client = SceneClient.connect(srv.url, use_shm=True)
        try:
            # 1. Control A: No robot registered -> global lowest horizontal plane (room floor z ~= 0.0),
            #    while support_planes exposes both surfaces with xy_bounds_m and inlier_area_m2.
            sc_no_robot = client.open_scene("support_plane_global")
            ing_global = sc_no_robot.writer.ingest_frames(
                [frame_multi],
                config=IngestConfig(enable_entity_graph=True, stride=2),
            )
            assert ing_global.support_plane_z_m == pytest.approx(0.0, abs=0.025), ing_global
            assert len(ing_global.support_planes) >= 2, ing_global.support_planes
            assert all(pl["xy_bounds_m"] is not None and len(pl["xy_bounds_m"]) == 4 for pl in ing_global.support_planes)
            assert all(pl["inlier_area_m2"] > 0.05 for pl in ing_global.support_planes)
            assert all(pl["intersects_reach_envelope"] is None for pl in ing_global.support_planes)

            ent_global = sc_no_robot.queries.entities()
            assert ent_global.support_plane_z_m == pytest.approx(0.0, abs=0.025)
            assert len(ent_global.support_planes) == len(ing_global.support_planes)

            # 2. Control B: RobotSpec with preferred_reach_range_m + RobotState base & effector above counter
            #    -> selects foreground work counter (z ~= 0.85) over room floor (z ~= 0.0) over HTTP+SHM!
            robot_spec = RobotSpec(
                robot_id="arm0",
                effectors={
                    "default": EffectorSpec(
                        preferred_reach_range_m=(0.24, 0.86),
                        max_jaw_width_m=0.08,
                    )
                },
            )
            T_eff = np.eye(4, dtype=np.float64)
            T_eff[:3, 3] = (0.48, 0.0, 1.06)
            sc_reach = client.open_scene("support_plane_reach_bounded", SceneOpenParams(robot=robot_spec))
            ing_reach = sc_reach.writer.ingest_frames(
                [frame_multi],
                config=IngestConfig(enable_entity_graph=True, stride=2),
                robot_state=RobotState(
                    robot_id="arm0",
                    base_pose_xyyaw=(0.0, 0.0, 0.0),
                    effectors={"default": EffectorState(pose_se3=T_eff)},
                ),
            )
            assert ing_reach.support_plane_z_m == pytest.approx(0.85, abs=0.025), (
                ing_reach.support_plane_z_m,
                ing_reach.support_planes,
            )
            assert len(ing_reach.support_planes) >= 2, ing_reach.support_planes
            p0 = ing_reach.support_planes[0]
            assert p0["plane_id"] == "plane:0"
            assert p0["z_m"] == pytest.approx(0.85, abs=0.025)
            assert p0["intersects_reach_envelope"] is True
            assert p0["inlier_area_m2"] > 0.15
            assert p0["xy_bounds_m"] is not None
            # Floor plane is still reported as a lower-ranked secondary plane (not discarded!)
            floor_planes = [pl for pl in ing_reach.support_planes[1:] if abs(float(pl["z_m"])) <= 0.03]
            assert len(floor_planes) >= 1, ing_reach.support_planes
            assert floor_planes[0]["intersects_reach_envelope"] is False

            ent_reach = sc_reach.queries.entities()
            assert ent_reach.support_plane_z_m == pytest.approx(0.85, abs=0.025)
            assert ent_reach.support_planes[0]["z_m"] == pytest.approx(0.85, abs=0.025)
            assert ent_reach.support_planes[0]["intersects_reach_envelope"] is True
            # Block resting on counter is present and supported by plane:0 (countertop)
            assert any(
                "plane:0" in (st.get("supported_by") or ())
                and float(st["obb"]["center_xyz_m"][2]) > 0.85
                for st in ent_reach.entity_states_3d.values()
            ), ent_reach.entity_states_3d

            # 3. Control C: Historical at_cursor time-travel preserves revision-pinned support_plane_z_m & support_planes
            c_reach = ing_reach.cursor
            ing_override = sc_reach.writer.ingest_frames(
                [frame_multi],
                config=IngestConfig(enable_entity_graph=True, stride=2),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            # Explicit plane_hint always overrides reach selection
            assert ing_override.support_plane_z_m == pytest.approx(0.0, abs=1e-3)
            ent_hist = sc_reach.queries.entities(at_cursor=c_reach)
            assert ent_hist.support_plane_z_m == pytest.approx(0.85, abs=0.025)
            assert ent_hist.support_planes[0]["z_m"] == pytest.approx(0.85, abs=0.025)

            # 4. Control D: RobotState effector pose ONLY (no RobotSpec reach range) still selects counter over floor
            sc_eff_only = client.open_scene("support_plane_effector_only")
            ing_eff = sc_eff_only.writer.ingest_frames(
                [frame_multi],
                config=IngestConfig(enable_entity_graph=True, stride=2),
                robot_state=RobotState(
                    robot_id="default",
                    effectors={"default": EffectorState(pose_se3=T_eff)},
                ),
            )
            assert ing_eff.support_plane_z_m == pytest.approx(0.85, abs=0.025), (
                ing_eff.support_plane_z_m,
                ing_eff.support_planes,
            )
        finally:
            client.close()


def test_stationary_entity_closeup_partial_mask_live_depth_reclaim_and_no_creep() -> None:
    """Stationary named entity under close-up 2D mask dropout reclaims live foreground depth strictly inside prev OBB without residual theft or creep; relocating disables reclaim."""
    vessel_body = {"id": "body", "center": (0.55, 0.24, 0.08), "extents": (0.09, 0.09, 0.16), "rgb": (55, 45, 40)}
    vessel_handle = {"id": "handle", "center": (0.485, 0.24, 0.08), "extents": (0.04, 0.022, 0.10), "rgb": (175, 180, 185)}
    neighbor_wall = {"id": "wall", "center": (0.64, 0.24, 0.14), "extents": (0.05, 0.18, 0.28), "rgb": (90, 95, 100)}
    obs_t0, masks_t0 = render_box_scene_rgbd(
        camera_id="overview", cam_pos=(0.25, -0.05, 0.42), target=(0.54, 0.24, 0.08),
        boxes=[vessel_body, vessel_handle, neighbor_wall], width=180, height=140, fx=200.0, fy=200.0,
        table_z=0.0, observation_ns=1_000_000_000,
    )
    body_only_mask = masks_t0["body"]
    handle_mask = masks_t0["handle"]
    full_mask = body_only_mask | handle_mask
    assert int(handle_mask.sum()) >= 20 and int(body_only_mask.sum()) >= 50

    from tests._scene_helpers import make_lookat_pose

    def _view(obs: Any, cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> CalibratedViewAdapter:
        _, _, T_wc = make_lookat_pose(cam_pos, target)
        return CalibratedViewAdapter(
            camera_id=obs.camera_id, rgb_u8=obs.rgb, depth_m=obs.depth_m,
            intrinsics_3x3=obs.intrinsics_matrix, world_from_camera_4x4=T_wc,
        )

    # Tick 0: full mask verifies both body and handle
    v0 = _view(obs_t0, (0.25, -0.05, 0.42), (0.54, 0.24, 0.08))
    g0 = build_volumetric_entity_graph(
        [v0],
        mask_hints=[EntityMaskHint2D(camera_id="overview", mask_bool_hw=full_mask, entity_id_hint="carafe", confidence=0.95)],
        support_plane_z_m=0.0, clustering_mode="hybrid", voxel_size_m=0.01, stride=1,
    )
    st0 = g0.entity_states_3d["carafe"]
    ext0_x = float(np.max(np.abs(st0.obb.rotation_matrix()[0, :]) * st0.obb.extents_array()))
    assert ext0_x >= 0.095, st0.obb.extents_xyz_m

    # Ticks 1..3: 2D mask drops the protruding handle while object stays stationary;
    # live depth strictly inside prev OBB is reclaimed without creeping into neighbor_wall!
    prev = g0.entity_states_3d
    for _ in range(3):
        gk = build_volumetric_entity_graph(
            [v0],
            mask_hints=[EntityMaskHint2D(camera_id="overview", mask_bool_hw=body_only_mask, entity_id_hint="carafe", confidence=0.95)],
            support_plane_z_m=0.0, prev_states=prev, clustering_mode="hybrid", voxel_size_m=0.01, stride=1,
        )
        stk = gk.entity_states_3d["carafe"]
        assert "prior_obb_live_depth_reclaim" in stk.provenance_sources
        c_k, R_k, h_k = stk.obb.center_array(), stk.obb.rotation_matrix(), 0.5 * stk.obb.extents_array()
        x_lo = float(c_k[0] - np.sum(np.abs(R_k[0, :]) * h_k))
        x_hi = float(c_k[0] + np.sum(np.abs(R_k[0, :]) * h_k))
        assert x_lo <= 0.490, f"handle lost from carafe OBB: x_lo={x_lo}"
        assert x_hi <= 0.610, f"ratchet creep into neighbor wall: x_hi={x_hi}"
        prev = gk.entity_states_3d

    # Tick 4: vessel genuinely relocates +20cm in -Y -> reclaim MUST NOT grab old position!
    moved_body = {"id": "body", "center": (0.55, 0.04, 0.08), "extents": (0.09, 0.09, 0.16), "rgb": (55, 45, 40)}
    obs_t4, masks_t4 = render_box_scene_rgbd(
        camera_id="overview", cam_pos=(0.25, -0.05, 0.42), target=(0.54, 0.14, 0.08),
        boxes=[moved_body, neighbor_wall], width=180, height=140, fx=200.0, fy=200.0,
        table_z=0.0, observation_ns=5_000_000_000,
    )
    g4 = build_volumetric_entity_graph(
        [_view(obs_t4, (0.25, -0.05, 0.42), (0.54, 0.14, 0.08))],
        mask_hints=[EntityMaskHint2D(camera_id="overview", mask_bool_hw=masks_t4["body"], entity_id_hint="carafe", confidence=0.95)],
        support_plane_z_m=0.0, prev_states=prev, clustering_mode="hybrid", voxel_size_m=0.01, stride=1,
    )
    st4 = g4.entity_states_3d["carafe"]
    assert "prior_obb_live_depth_reclaim" not in st4.provenance_sources
    assert st4.obb.center_xyz_m[1] < 0.10, st4.obb.center_xyz_m

    # Direct invariance test for fit_oriented_box_3d: 24-point protruding handle on a 5000-point dense body
    # must NEVER be dropped or jitter by 20mm due to index-order subsampling!
    from evidencescene.volumetric.geometry_ops import fit_oriented_box_3d

    rng = np.random.default_rng(7)
    body_pts = np.column_stack([rng.uniform(0.51, 0.61, 5000), rng.uniform(0.19, 0.29, 5000), rng.uniform(0.90, 1.06, 5000)])
    handle_pts = np.column_stack([rng.uniform(0.475, 0.483, 24), rng.uniform(0.252, 0.260, 24), rng.uniform(0.93, 1.01, 24)])
    pts_a = np.vstack([body_pts, handle_pts])
    pts_b = pts_a[rng.permutation(len(pts_a))]
    obb_a = fit_oriented_box_3d(pts_a)
    obb_b = fit_oriented_box_3d(pts_b)
    assert np.allclose(obb_a.extents_array(), obb_b.extents_array(), atol=0.005)
    ca, Ra, ha = obb_a.center_array(), obb_a.rotation_matrix(), 0.5 * obb_a.extents_array()
    assert float(ca[0] - np.sum(np.abs(Ra[0, :]) * ha)) <= 0.483, obb_a.extents_xyz_m


def test_stationary_entity_zero_mask_dropout_live_depth_continuity_and_no_appliance_swallow() -> None:
    """Transient 0-mask dropout preserves live-depth continuity inside prev OBB; removed objects are never fabricated or bound to touching larger fixtures."""
    from tests._scene_helpers import make_lookat_pose

    carafe = {"id": "carafe", "center": (0.53, 0.24, 0.08), "extents": (0.10, 0.09, 0.16), "rgb": (60, 50, 45)}
    appliance = {"id": "appliance", "center": (0.64, 0.24, 0.18), "extents": (0.12, 0.24, 0.36), "rgb": (40, 42, 46)}
    cup = {"id": "cup", "center": (0.50, -0.14, 0.05), "extents": (0.07, 0.07, 0.10), "rgb": (195, 160, 120)}
    cam_pos, target = (0.18, -0.04, 0.44), (0.54, 0.08, 0.10)
    obs0, masks0 = render_box_scene_rgbd(
        camera_id="overview", cam_pos=cam_pos, target=target,
        boxes=[carafe, appliance, cup], width=200, height=150, fx=210.0, fy=210.0,
        table_z=0.0, observation_ns=1_000_000_000,
    )
    _, _, T_wc = make_lookat_pose(cam_pos, target)
    v0 = CalibratedViewAdapter(
        camera_id="overview", rgb_u8=obs0.rgb, depth_m=obs0.depth_m,
        intrinsics_3x3=obs0.intrinsics_matrix, world_from_camera_4x4=T_wc,
    )
    # Tick 0: both carafe and cup segmented by 2D masks
    g0 = build_volumetric_entity_graph(
        [v0],
        mask_hints=[
            EntityMaskHint2D(camera_id="overview", mask_bool_hw=masks0["carafe"], entity_id_hint="carafe", concept_label="carafe", confidence=0.9),
            EntityMaskHint2D(camera_id="overview", mask_bool_hw=masks0["cup"], entity_id_hint="cup", concept_label="cup", confidence=0.9),
        ],
        support_plane_z_m=0.0, clustering_mode="hybrid", voxel_size_m=0.01, stride=1,
    )
    st0 = g0.entity_states_3d["carafe"]
    assert float(np.max(st0.obb.extents_array())) < 0.22

    # Tick 1: transient 0-mask dropout on carafe while cup still has a mask and carafe has NOT moved
    g1 = build_volumetric_entity_graph(
        [v0],
        mask_hints=[
            EntityMaskHint2D(camera_id="overview", mask_bool_hw=masks0["cup"], entity_id_hint="cup", concept_label="cup", confidence=0.9),
        ],
        support_plane_z_m=0.0, prev_states=g0.entity_states_3d,
        verified_entity_anchors={"carafe": st0.obb.center_xyz_m},
        clustering_mode="hybrid", voxel_size_m=0.01, stride=1,
    )
    st1 = g1.entity_states_3d["carafe"]
    assert "prior_obb_live_depth_continuity" in st1.provenance_sources
    assert st1.visibility == "verified"
    assert float(np.max(st1.obb.extents_array())) < 0.22, f"swallowed touching appliance: {st1.obb.extents_xyz_m}"
    assert st1.height.z_max_m < 0.20, st1.height

    # Tick 2 (negative control): carafe physically removed -> live-depth continuity MUST NOT fabricate it,
    # and anchor guard MUST NOT bind `carafe` to the larger touching `appliance`!
    obs2, masks2 = render_box_scene_rgbd(
        camera_id="overview", cam_pos=cam_pos, target=target,
        boxes=[appliance, cup], width=200, height=150, fx=210.0, fy=210.0,
        table_z=0.0, observation_ns=2_000_000_000,
    )
    v2 = CalibratedViewAdapter(
        camera_id="overview", rgb_u8=obs2.rgb, depth_m=obs2.depth_m,
        intrinsics_3x3=obs2.intrinsics_matrix, world_from_camera_4x4=T_wc,
    )
    g2 = build_volumetric_entity_graph(
        [v2],
        mask_hints=[
            EntityMaskHint2D(camera_id="overview", mask_bool_hw=masks2["cup"], entity_id_hint="cup", concept_label="cup", confidence=0.9),
        ],
        support_plane_z_m=0.0, prev_states=g1.entity_states_3d,
        verified_entity_anchors={"carafe": (0.58, 0.24, 0.10)},
        clustering_mode="hybrid", voxel_size_m=0.01, stride=1,
    )
    st2 = g2.entity_states_3d.get("carafe")
    if st2 is not None:
        assert "prior_obb_live_depth_continuity" not in st2.provenance_sources
        assert st2.visibility != "verified" or float(np.max(st2.obb.extents_array())) < 0.25


def test_directional_subregion_compares_surface_returns_without_binding_touching_entities():
    from evidencescene.volumetric import CalibratedViewAdapter, EntityMaskHint2D
    from evidencescene.volumetric.entity_graph import _surface_subregion_evidence

    def camera(cid, dx, depth=.5):
        pose = np.eye(4)
        pose[0, 3] = dx
        return CalibratedViewAdapter(cid, np.zeros((64, 64, 3), np.uint8),
            np.full((64, 64), depth, np.float32), np.array([[100.,0.,32.],[0.,100.,32.],[0.,0.,1.]]), pose)

    views = {v.camera_id: v for v in (camera("source", 0), camera("left", -.03), camera("right", .03))}
    def mask(cid, x0, x1, y0, y1):
        # Project a rectangle on the z=.5 measured plane into the chosen camera.
        dx = round(200 * views[cid].world_from_camera_4x4[0, 3])
        pixels = np.zeros((64, 64), dtype=bool)
        pixels[y0:y1, x0-dx:x1-dx] = True
        return EntityMaskHint2D(cid, mask_bool_hw=pixels, observed_instance_mask=True)

    source = [mask("source", 29, 36, 27, 39)]
    left = mask("left", 22, 43, 22, 42)
    right = mask("right", 22, 43, 22, 42)
    pair = _surface_subregion_evidence(source, [left, right], views)
    assert pair["status"] == "corroborated_surface_subset" and pair["attachment_status"] == "unverified"
    other = mask("right", 36, 50, 22, 42)  # Adjacent: exactly touching in the depth image.
    assert _surface_subregion_evidence(source, [other], views) is None
    from dataclasses import replace
    reconciled = replace(left, observed_instance_mask=False, mask_derivation="reconciled_instances")
    assert _surface_subregion_evidence(source, [reconciled, other], views)["status"] == "derived_overlap_contradicted"
    assert _surface_subregion_evidence(source, [reconciled], views)["status"] == "derived_overlap_only"
    assert _surface_subregion_evidence(source, [left, other], views)["status"] == "conflicting_observations"
    equal = mask("left", 29, 36, 27, 39)
    assert _surface_subregion_evidence(source, [equal], views) is None
    views["right"] = camera("right", .03, depth=.47)  # Foreground hides the purported shared surface.
    assert _surface_subregion_evidence(source, [right], views) is None
    assert _surface_subregion_evidence(source, [left, right], views)["status"] == "single_view_support"
