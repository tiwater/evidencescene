"""Regression & contract tests for v016 Plane-2 geometry, continuity, and pregrasp FOV fixes.

Covers pure-3D calibrated physics (zero benchmark/object-class coupling):
  1. Single-camera redundant high-overlap lower-confidence same-concept fragment reconciliation
     vs preserved ambiguity on side-by-side touching or comparable-confidence peers.
  2. Voxel-sparse through-hole nested part-on-parent containment (`part_of` without poisoning
     `label_ambiguity`), plus sibling cutout separation on a shared parent container.
  3. Planar-rim recessed aperture detection under oblique camera views & 2 px mask rim bleed
     vs solid raised objects, flush decals, and partially foreground-occluded silhouettes.
  4. Small (~6.6 cm) concave hollow bowl `is_hollow=True` and `rim_pinch` synthesis vs solid puck.
  5. Pregrasp registered tool-capsule FOV certification in `propose_contacts` with exact
     `SweptPathQuery` parity, plus fail-closed `unknown` when no safe standoff stays in FOV.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
import pytest

from evidencescene import (
    EffectorSpec,
    GripperSpec,
    IngestConfig,
    PlaneHint,
    RobotSpec,
    SceneClient,
    SweptPathQuery,
)
from evidencescene.affordance.analyzer import AffordanceAnalyzer
from evidencescene.spatial_relations import SpatialRelationEvaluator
from evidencescene.spatial_runtime import EvidenceSceneRuntime
from evidencescene.volumetric import CalibratedViewAdapter
from evidencescene.volumetric.shape_descriptors import compute_2d_silhouette_shape_descriptors
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D


def _look_at_opencv(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z_axis = t - c
    z_axis /= np.linalg.norm(z_axis)
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = c
    return T


def _render_raycast_boxes(
    camera_id: str,
    cam_pos: Sequence[float],
    target: Sequence[float],
    *,
    boxes: Sequence[dict[str, Any]],
    width: int = 240,
    height: int = 180,
    fx: float = 240.0,
    fy: float = 240.0,
    table_z: float = 0.0,
    camera_role: str = "fixed",
    observation_ns: int = 1_000_000_000,
    observation_id: str = "obs_0",
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    T_wc = _look_at_opencv(cam_pos, target)
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    dirs_w = dirs_cam @ T_wc[:3, :3].T
    orig = T_wc[:3, 3]

    t_hit = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), (210, 210, 205), dtype=np.uint8)
    label_id = np.full((height, width), -1, dtype=np.int32)

    # Support table plane z = table_z
    dz = dirs_w[..., 2]
    t_tbl = np.where(np.abs(dz) > 1e-6, (table_z - orig[2]) / np.where(np.abs(dz) > 1e-6, dz, 1.0), np.inf)
    hit_tbl = t_tbl > 0.05
    t_hit = np.where(hit_tbl, t_tbl, t_hit)

    for bi, box in enumerate(boxes):
        ctr = np.asarray(box["center"], dtype=np.float64)
        ext = np.asarray(box["extents"], dtype=np.float64)
        lo = ctr - 0.5 * ext
        hi = ctr + 0.5 * ext
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)
        t0 = (lo - orig) * inv_d
        t1 = (hi - orig) * inv_d
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_hit)
        if np.any(hit):
            t_hit = np.where(hit, tmin, t_hit)
            rgb[hit] = tuple(int(c) for c in box.get("color", (120, 80, 160)))
            label_id[hit] = bi

    # Convert ray parameter t_hit (along optical z_cam = 1) directly into optical depth z_cam!
    # Since dirs_cam[..., 2] == 1.0, t_hit == optical depth z_cam!
    depth_m = np.where(np.isfinite(t_hit), t_hit, 0.0).astype(np.float32)
    masks: dict[str, np.ndarray] = {}
    for bi, box in enumerate(boxes):
        masks[str(box["name"])] = label_id == bi

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        mount=camera_role,
        sensor_clock_id="sim-clk",
        observation_ns=observation_ns,
        observation_id=observation_id,
    )
    return frame, masks


def _star_polygon(cx: float, cy: float, r_outer: float, r_inner: float, n_pts: int = 5) -> np.ndarray:
    pts = []
    for k in range(2 * n_pts):
        ang = -0.5 * math.pi + k * math.pi / float(n_pts)
        r = r_outer if (k % 2 == 0) else r_inner
        pts.append([cx + r * math.cos(ang), cy + r * math.sin(ang)])
    return np.asarray(pts, dtype=np.float64)


def _point_in_poly_mask(xs: np.ndarray, ys: np.ndarray, poly: np.ndarray) -> np.ndarray:
    inside = np.zeros_like(xs, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        cond = ((y1 > ys) != (y2 > ys)) & (xs < (x2 - x1) * (ys - y1) / ((y2 - y1) + 1e-12) + x1)
        inside ^= cond
    return inside


def _render_lid_with_recessed_cutouts(
    camera_id: str,
    cam_pos: Sequence[float],
    target: Sequence[float],
    *,
    box_center_xy: tuple[float, float] = (0.0, 0.0),
    box_extents: tuple[float, float, float] = (0.16, 0.15, 0.13),
    cutouts: Sequence[dict[str, Any]],
    width: int = 320,
    height: int = 240,
    fx: float = 340.0,
    fy: float = 340.0,
    table_z: float = 0.0,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast a hollow box whose top lid contains true recessed geometric polygon cutouts."""
    T_wc = _look_at_opencv(cam_pos, target)
    cx_i, cy_i = (width - 1) * 0.5, (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx_i], [0.0, fy, cy_i], [0.0, 0.0, 1.0]], dtype=np.float64)

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(uu - cx_i) / fx, (vv - cy_i) / fy, np.ones_like(uu)], axis=-1)
    dirs_w = dirs_cam @ T_wc[:3, :3].T
    orig = T_wc[:3, 3]

    bx, by = box_center_xy
    ex, ey, ez = box_extents
    z_top = table_z + ez

    dz = dirs_w[..., 2]
    safe_dz = np.where(np.abs(dz) > 1e-6, dz, 1.0)
    t_tbl = np.where(np.abs(dz) > 1e-6, (table_z - orig[2]) / safe_dz, np.inf)
    t_hit = np.where(t_tbl > 0.05, t_tbl, np.inf)
    rgb = np.full((height, width, 3), (210, 210, 205), dtype=np.uint8)

    # Intersect solid outer box first
    lo = np.array([bx - 0.5 * ex, by - 0.5 * ey, table_z], dtype=np.float64)
    hi = np.array([bx + 0.5 * ex, by + 0.5 * ey, z_top], dtype=np.float64)
    inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)
    t0 = (lo - orig) * inv_d
    t1 = (hi - orig) * inv_d
    tmin = np.max(np.minimum(t0, t1), axis=-1)
    tmax = np.min(np.maximum(t0, t1), axis=-1)
    hit_box = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_hit)

    # Identify top-lid hits vs cutout openings (where rays drop down to floor/recess depth)
    t_lid = np.where(np.abs(dz) > 1e-6, (z_top - orig[2]) / safe_dz, np.inf)
    hit_xy_lid = orig[None, None, :2] + t_lid[..., None] * dirs_w[..., :2]
    on_lid_face = hit_box & (np.abs(tmin - t_lid) <= 1e-3)

    t_final = np.where(hit_box, tmin, t_hit)
    rgb[hit_box] = (205, 165, 115)
    box_mask = hit_box.copy()
    cutout_masks: dict[str, np.ndarray] = {}

    for c_spec in cutouts:
        cname = str(c_spec["name"])
        poly = np.asarray(c_spec["poly_xy"], dtype=np.float64)
        recess_depth_m = float(c_spec["recess_depth_m"])
        in_cut = on_lid_face & _point_in_poly_mask(hit_xy_lid[..., 0], hit_xy_lid[..., 1], poly)
        z_floor = z_top - recess_depth_m
        t_rec = np.where(np.abs(dz) > 1e-6, (z_floor - orig[2]) / safe_dz, np.inf)
        t_final = np.where(in_cut, t_rec, t_final)
        rgb[in_cut] = tuple(int(v) for v in c_spec.get("color", (35, 35, 40)))
        cutout_masks[cname] = in_cut

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=np.where(np.isfinite(t_final), t_final, 0.0).astype(np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        mount="fixed",
        sensor_clock_id="sim-clk",
        observation_ns=1_000_000_000,
        observation_id=f"{camera_id}_obs",
    )
    return frame, {"parent_box": box_mask, **cutout_masks}


def _render_concave_bowl_or_puck(
    camera_id: str,
    cam_pos: Sequence[float],
    target: Sequence[float],
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    outer_r_m: float = 0.0335,
    inner_r_m: float = 0.0255,
    rim_z_m: float = 0.032,
    floor_z_m: float = 0.005,
    table_z: float = 0.010,
    solid_puck: bool = False,
    width: int = 260,
    height: int = 200,
    fx: float = 280.0,
    fy: float = 280.0,
) -> tuple[CalibratedRGBDFrame, np.ndarray]:
    """Render a calibrated overhead view of a small (~6.7 cm) hollow bowl or identical-size solid puck."""
    T_wc = _look_at_opencv(cam_pos, target)
    cx_i, cy_i = (width - 1) * 0.5, (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx_i], [0.0, fy, cy_i], [0.0, 0.0, 1.0]], dtype=np.float64)

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(uu - cx_i) / fx, (vv - cy_i) / fy, np.ones_like(uu)], axis=-1)
    dirs_w = dirs_cam @ T_wc[:3, :3].T
    orig = T_wc[:3, 3]
    dz = dirs_w[..., 2]
    safe_dz = np.where(np.abs(dz) > 1e-6, dz, 1.0)

    def _plane_xy(z_p: float) -> tuple[np.ndarray, np.ndarray]:
        t_p = (z_p - orig[2]) / safe_dz
        xy_p = orig[None, None, :2] + t_p[..., None] * dirs_w[..., :2]
        return t_p, xy_p

    t_tbl, _ = _plane_xy(table_z)
    t_rim, xy_rim = _plane_xy(rim_z_m)
    t_flr, xy_flr = _plane_xy(floor_z_m)

    r_rim = np.hypot(xy_rim[..., 0] - center_xy[0], xy_rim[..., 1] - center_xy[1])
    r_flr = np.hypot(xy_flr[..., 0] - center_xy[0], xy_flr[..., 1] - center_xy[1])

    t_hit = t_tbl.copy()
    rgb = np.full((height, width, 3), (210, 210, 205), dtype=np.uint8)
    ent_mask = np.zeros((height, width), dtype=bool)

    if solid_puck:
        on_top = r_rim <= outer_r_m
        t_hit = np.where(on_top, t_rim, t_hit)
        rgb[on_top] = (45, 95, 200)
        ent_mask = on_top
    else:
        on_rim = (r_rim <= outer_r_m) & (r_rim >= inner_r_m)
        in_cavity = (r_rim < inner_r_m) & (r_flr <= outer_r_m)
        t_hit = np.where(in_cavity, t_flr, t_hit)
        t_hit = np.where(on_rim, t_rim, t_hit)
        rgb[in_cavity] = (30, 65, 150)
        rgb[on_rim] = (45, 95, 200)
        ent_mask = on_rim | in_cavity

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=np.where(t_hit > 0.05, t_hit, 0.0).astype(np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        mount="fixed",
        sensor_clock_id="sim-clk",
        observation_ns=1_000_000_000,
        observation_id="bowl_obs",
    )
    return frame, ent_mask


def test_single_camera_overlapping_lower_conf_fragment_reconciled_while_touching_peers_stay_ambiguous() -> None:
    """Single-camera high-overlap lower-conf same-concept edge sliver is reconciled cleanly,
    while touching peers and comparable-confidence masks preserve strict label_ambiguity."""
    frame, masks = _render_raycast_boxes(
        "main",
        cam_pos=(0.0, -0.35, 0.55),
        target=(0.0, 0.0, 0.02),
        boxes=[
            {"name": "pad", "center": (0.0, 0.0, 0.015), "extents": (0.13, 0.11, 0.03), "color": (105, 45, 130)},
        ],
    )
    pad_m = masks["pad"]
    ys, xs = np.nonzero(pad_m)
    x_cut = int(np.percentile(xs, 75))
    # Contiguous right-edge sliver overlapping >= 75% of its pixels inside `pad_m`
    sliver_m = pad_m & (np.arange(pad_m.shape[1])[None, :] >= x_cut)
    # Extend 1 px outward to mimic a slightly noisy edge sliver
    sliver_m = (cv2.dilate(sliver_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (
        np.arange(pad_m.shape[1])[None, :] >= x_cut
    )

    rt = EvidenceSceneRuntime("world")
    rt.ingest_frames(
        [frame],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("main", mask_bool_hw=pad_m, entity_id_hint="purple pad", concept_label="purple pad", confidence=0.79, observed_instance_mask=True),
            EntityMaskHint2D("main", mask_bool_hw=sliver_m, entity_id_hint="purple pad_1", concept_label="purple pad", confidence=0.41, observed_instance_mask=True),
        ],
    )
    out = rt.get_entity_states()
    assert out["ambiguous_entity_ids"] == []
    assert "purple pad" in out["entity_states_3d"]
    assert "purple pad_1" not in out["entity_states_3d"]
    st = rt.snapshot().entity_states_3d["purple pad"]
    assert st.concept_label == "purple pad"
    assert not st.metrics.get("label_ambiguity")
    assert st.metrics.get("reconciled_overlap_fragment_count") == 1
    assert "purple pad_1" in (st.metrics.get("reconciled_overlap_fragment_hints") or [])

    # Negative control A: comparable confidence (0.79 vs 0.72, delta < 0.15) stays strictly ambiguous
    rt_eq = EvidenceSceneRuntime("world")
    rt_eq.ingest_frames(
        [frame],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("main", mask_bool_hw=pad_m, entity_id_hint="purple pad", concept_label="purple pad", confidence=0.79, observed_instance_mask=True),
            EntityMaskHint2D("main", mask_bool_hw=sliver_m, entity_id_hint="purple pad_1", concept_label="purple pad", confidence=0.72, observed_instance_mask=True),
        ],
    )
    out_eq = rt_eq.get_entity_states()
    assert set(out_eq["ambiguous_entity_ids"]) == {"purple pad", "purple pad_1"}

    # Negative control B: side-by-side touching same-concept blocks with different confidences stay ambiguous
    f_touch, m_touch = _render_raycast_boxes(
        "main",
        cam_pos=(0.0, -0.35, 0.55),
        target=(0.0, 0.0, 0.03),
        boxes=[
            {"name": "block", "center": (-0.04, 0.0, 0.03), "extents": (0.08, 0.07, 0.06), "color": (105, 45, 130)},
            {"name": "block_1", "center": (0.04, 0.0, 0.03), "extents": (0.08, 0.07, 0.06), "color": (105, 45, 130)},
        ],
    )
    rt_t = EvidenceSceneRuntime("world")
    rt_t.ingest_frames(
        [f_touch],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("main", mask_bool_hw=m_touch["block"], entity_id_hint="block", concept_label="block", confidence=0.90, observed_instance_mask=True),
            EntityMaskHint2D("main", mask_bool_hw=m_touch["block_1"], entity_id_hint="block_1", concept_label="block", confidence=0.40, observed_instance_mask=True),
        ],
    )
    out_t = rt_t.get_entity_states()
    assert set(out_t["ambiguous_entity_ids"]) == {"block", "block_1"}


def test_sparse_through_hole_nested_part_sets_part_of_without_ambiguity_and_sibling_holes_separate() -> None:
    """Through-hole cutouts whose OBB swells from interior floor depth still bind `part_of` to parent
    without triggering `label_ambiguity` or nulling `concept_label`; sibling cutouts stay unambiguous."""
    star_poly = _star_polygon(-0.032, 0.010, r_outer=0.024, r_inner=0.010, n_pts=5)
    tri_poly = _star_polygon(0.034, -0.012, r_outer=0.022, r_inner=0.011, n_pts=3)
    frame, masks = _render_lid_with_recessed_cutouts(
        "head",
        cam_pos=(0.0, -0.28, 0.52),
        target=(0.0, 0.0, 0.13),
        cutouts=[
            {"name": "star_hole", "poly_xy": star_poly, "recess_depth_m": 0.125},
            {"name": "tri_hole", "poly_xy": tri_poly, "recess_depth_m": 0.125},
        ],
    )
    # Dilate cutout masks by 2 px so both rim top (z=0.13) and recessed floor (z=0.005) enter the 3D cloud,
    # reproducing through-hole OBB inflation while keeping voxel occupancy sparse relative to parent_box.
    k5 = np.ones((5, 5), dtype=np.uint8)
    star_bleed = cv2.dilate(masks["star_hole"].astype(np.uint8), k5) > 0
    tri_bleed = cv2.dilate(masks["tri_hole"].astype(np.uint8), k5) > 0

    rt = EvidenceSceneRuntime("world")
    rt.ingest_frames(
        [frame],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("head", mask_bool_hw=masks["parent_box"], entity_id_hint="sorter_box", concept_label="sorter_box", confidence=0.95, observed_instance_mask=True),
            EntityMaskHint2D("head", mask_bool_hw=star_bleed, entity_id_hint="star_cutout", concept_label="star_cutout", confidence=0.84, observed_instance_mask=True),
            EntityMaskHint2D("head", mask_bool_hw=tri_bleed, entity_id_hint="tri_cutout", concept_label="tri_cutout", confidence=0.81, observed_instance_mask=True),
        ],
    )
    out = rt.get_entity_states()
    snap = rt.snapshot()
    assert out["ambiguous_entity_ids"] == []
    st_box = snap.entity_states_3d["sorter_box"]
    st_star = snap.entity_states_3d["star_cutout"]
    st_tri = snap.entity_states_3d["tri_cutout"]
    assert st_box.concept_label == "sorter_box"
    assert st_star.concept_label == "star_cutout"
    assert st_tri.concept_label == "tri_cutout"
    assert "sorter_box" in st_star.part_of
    assert "sorter_box" in st_tri.part_of
    assert "sorter_box" in st_star.contained_in
    assert not st_box.metrics.get("label_ambiguity")
    assert not st_star.metrics.get("label_ambiguity")


def test_planar_rim_recessed_aperture_oblique_and_rim_bleed_vs_solid_and_occluded() -> None:
    """Oblique-view recessed cutout with 2 px rim bleed reports `is_recessed_aperture=True`,
    while raised solid blocks, flush decals, and partially occluded shapes stay honest."""
    star_poly = _star_polygon(0.0, 0.0, r_outer=0.026, r_inner=0.011, n_pts=5)
    # 40-degree oblique camera looking at planar lid with recessed star cutout
    frame_rec, masks_rec = _render_lid_with_recessed_cutouts(
        "hand_right",
        cam_pos=(0.0, -0.30, 0.42),
        target=(0.0, 0.0, 0.13),
        cutouts=[{"name": "star_hole", "poly_xy": star_poly, "recess_depth_m": 0.08}],
    )
    view_rec = CalibratedViewAdapter.from_calibrated_frame(frame_rec)
    # Dilate mask by 2 px to simulate detector boundary bleed onto lid rim
    bleed_mask = cv2.dilate(masks_rec["star_hole"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sd_rec = compute_2d_silhouette_shape_descriptors(bleed_mask, view=view_rec, mask_confidence=0.84)
    assert sd_rec["status"] == "verified", sd_rec
    assert sd_rec["is_recessed_aperture"] is True
    assert sd_rec["concavity_defect_count"] >= 4
    assert sd_rec["solidity"] < 0.85

    # Negative control A: flush 0 mm decal on same oblique planar lid -> is_recessed_aperture=False
    frame_flush, masks_flush = _render_lid_with_recessed_cutouts(
        "hand_right",
        cam_pos=(0.0, -0.30, 0.42),
        target=(0.0, 0.0, 0.13),
        cutouts=[{"name": "decal", "poly_xy": star_poly, "recess_depth_m": 0.0}],
    )
    sd_flush = compute_2d_silhouette_shape_descriptors(
        masks_flush["decal"], view=CalibratedViewAdapter.from_calibrated_frame(frame_flush)
    )
    assert sd_flush["status"] == "verified"
    assert sd_flush["is_recessed_aperture"] is False

    # Negative control B: raised solid block viewed obliquely -> is_recessed_aperture=False
    frame_solid, masks_solid = _render_raycast_boxes(
        "hand_right",
        cam_pos=(0.0, -0.30, 0.42),
        target=(0.0, 0.0, 0.03),
        boxes=[{"name": "solid_blk", "center": (0.0, 0.0, 0.025), "extents": (0.05, 0.05, 0.05), "color": (90, 50, 140)}],
    )
    sd_solid = compute_2d_silhouette_shape_descriptors(
        masks_solid["solid_blk"], view=CalibratedViewAdapter.from_calibrated_frame(frame_solid)
    )
    assert sd_solid["status"] == "verified"
    assert sd_solid["is_recessed_aperture"] is False

    # Negative control C: partial foreground occluder covering one side of the solid block -> unknown!
    frame_occ, masks_occ = _render_raycast_boxes(
        "hand_right",
        cam_pos=(0.0, -0.30, 0.42),
        target=(0.0, 0.0, 0.03),
        boxes=[
            {"name": "solid_blk", "center": (0.0, 0.0, 0.025), "extents": (0.05, 0.05, 0.05), "color": (90, 50, 140)},
            {"name": "occluder", "center": (0.025, -0.05, 0.06), "extents": (0.05, 0.03, 0.12), "color": (180, 180, 180)},
        ],
    )
    sd_occ = compute_2d_silhouette_shape_descriptors(
        masks_occ["solid_blk"], view=CalibratedViewAdapter.from_calibrated_frame(frame_occ)
    )
    assert sd_occ["status"] == "unknown"
    assert sd_occ["reason"] == "silhouette_occluded_by_foreground"


def test_small_concave_bowl_hollow_rim_and_rim_pinch_vs_solid_puck() -> None:
    """Small ~6.7 cm concave bowl with 27 mm depression reports `is_hollow=True` and produces
    certified `rim_pinch` proposals, while an identical-diameter solid puck remains `is_hollow=False`."""
    frame_bowl, mask_bowl = _render_concave_bowl_or_puck(
        "main",
        cam_pos=(0.0, -0.18, 0.46),
        target=(0.0, 0.0, 0.02),
        outer_r_m=0.0335,
        inner_r_m=0.0255,
        rim_z_m=0.032,
        floor_z_m=0.005,
        table_z=0.010,
        solid_puck=False,
    )
    rt = EvidenceSceneRuntime("world")
    rt.ingest_frames(
        [frame_bowl],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.010),
        mask_hints=[
            EntityMaskHint2D("main", mask_bool_hw=mask_bowl, entity_id_hint="small_bowl", concept_label="small_bowl", observed_instance_mask=True),
        ],
    )
    ev = SpatialRelationEvaluator(runtime=rt)
    aff = AffordanceAnalyzer(ev)
    cf, cf_ver = rt.resolve_clearance_field_for_cursor(rt.snapshot().cursor)
    v_bowl = aff.query_entity_affordances(
        "small_bowl",
        contact_mode="rim_pinch",
        keep_upright=True,
        max_jaw_width_m=0.08,
        min_support_clearance_m=0.008,
        approach_height_m=0.08,
        clearance_field=cf,
        clearance_field_version=cf_ver,
        entity_mask_by_camera={"main": mask_bowl},
        support_plane_z_m=0.010,
    )
    assert v_bowl.hollow_rim is not None
    assert v_bowl.hollow_rim.is_hollow is True
    assert v_bowl.hollow_rim.depression_m >= 0.020
    assert v_bowl.decision == "ready", (v_bowl.decision, v_bowl.reason, v_bowl.metrics)
    assert len(v_bowl.proposals) >= 1
    assert v_bowl.proposals[0].grasp_mode == "rim_pinch"

    # Negative control: identical 6.7 cm solid flat puck -> is_hollow=False & 0 rim_pinch proposals
    frame_puck, mask_puck = _render_concave_bowl_or_puck(
        "main",
        cam_pos=(0.0, -0.18, 0.46),
        target=(0.0, 0.0, 0.02),
        outer_r_m=0.0335,
        inner_r_m=0.0255,
        rim_z_m=0.032,
        floor_z_m=0.032,
        table_z=0.010,
        solid_puck=True,
    )
    rt_p = EvidenceSceneRuntime("world")
    rt_p.ingest_frames(
        [frame_puck],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.010),
        mask_hints=[
            EntityMaskHint2D("main", mask_bool_hw=mask_puck, entity_id_hint="solid_puck", concept_label="solid_puck", observed_instance_mask=True),
        ],
    )
    ev_p = SpatialRelationEvaluator(runtime=rt_p)
    aff_p = AffordanceAnalyzer(ev_p)
    cf_p, cf_ver_p = rt_p.resolve_clearance_field_for_cursor(rt_p.snapshot().cursor)
    v_puck = aff_p.query_entity_affordances(
        "solid_puck",
        contact_mode="rim_pinch",
        keep_upright=True,
        max_jaw_width_m=0.08,
        min_support_clearance_m=0.008,
        approach_height_m=0.08,
        clearance_field=cf_p,
        clearance_field_version=cf_ver_p,
        entity_mask_by_camera={"main": mask_puck},
        support_plane_z_m=0.010,
    )
    assert v_puck.hollow_rim is None or v_puck.hollow_rim.is_hollow is False
    assert v_puck.decision != "ready"
    assert len(v_puck.proposals) == 0


def test_propose_contacts_pregrasp_tool_capsule_fov_adjustment_and_swept_clearance_parity() -> None:
    """Fixed-camera `propose_contacts` selects a pregrasp height whose full registered tool capsule
    stays inside camera FOV (matching `SweptPathQuery`), and fails closed as `unknown` when NO safe
    standoff fits in FOV."""
    # Fixed oblique camera whose top frustum edge passes at z ~ 0.145 m above the target (y = 0.0),
    # so default +10 cm pregrasp (z = 0.130) + 5 cm tall upper tool capsule (top at z = 0.180)
    # exits the top of the camera FOV, whereas a +5 cm pregrasp (z = 0.080, top at z = 0.130) stays inside FOV!
    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, -0.055), radius_m=0.020)
    robot_spec = RobotSpec(
        robot_id="bot",
        effectors={
            "arm": EffectorSpec(
                max_jaw_width_m=0.08,
                finger_thickness_m=0.012,
                tool_capsules_local=(tool_cap,),
            )
        },
    )

    frame_ok, masks_ok = _render_raycast_boxes(
        "fixed_cam",
        cam_pos=(0.0, -0.45, 0.18),
        target=(0.0, 0.0, 0.00),
        boxes=[
            {"name": "target", "center": (0.0, 0.0, 0.015), "extents": (0.09, 0.028, 0.030), "color": (215, 110, 35)},
        ],
        width=240,
        height=180,
        fx=280.0,
        fy=280.0,
        camera_role="fixed",
    )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("trce_ok")
    scene.writer.upsert_robot(robot_spec)
    scene.writer.ingest_frames(
        [frame_ok],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("fixed_cam", mask_bool_hw=masks_ok["target"], entity_id_hint="target", concept_label="target", observed_instance_mask=True),
        ],
    )

    # Confirm default +10 cm pregrasp genuinely violates fixed-camera FOV under SweptPathQuery!
    T_high = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.130],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_low_start = T_high.copy()
    T_low_start[2, 3] = 0.055
    clr_high = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(T_low_start.tolist(), T_high.tolist()),
            exclude_entity_ids=("target",),
            exclude_support_plane_m=0.015,
        ),
        robot_id="bot",
        effector_id="arm",
    )
    assert clr_high.status == "unknown"
    assert clr_high.to_dict()["unknown_cause"] == "out_of_camera_fov"

    # Now call propose_contacts: must certify a lowered pregrasp whose tool capsule passes SweptPathQuery!
    prop_rcpt = scene.queries.propose_contacts(
        entity_id="target",
        contact_mode="antipodal",
        robot_id="bot",
        effector_id="arm",
    )
    assert prop_rcpt.status == "ready", (prop_rcpt.status, prop_rcpt.reason, prop_rcpt.metrics)
    best = prop_rcpt.best_candidate
    assert best is not None
    assert best["approach_clearance"]["decision"] == "clear"
    pre_pose = np.asarray(best["pregrasp_pose_4x4"], dtype=np.float64)
    assert pre_pose[2, 3] < 0.125  # Adjusted below the out-of-FOV default +10 cm height
    assert pre_pose[2, 3] >= 0.058  # Safely above the 3 cm target top surface

    clr_cert = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(T_low_start.tolist(), pre_pose.tolist()),
            exclude_entity_ids=("target",),
            exclude_support_plane_m=0.015,
        ),
        robot_id="bot",
        effector_id="arm",
    )
    assert clr_cert.status == "clear", clr_cert.to_dict()

    # Negative control (AC #2): target sits right under the top FOV edge so NO safe pregrasp height
    # (>= 3 cm above top + 5.5 cm tool height) stays inside fixed camera FOV -> MUST fail closed as unknown!
    frame_edge, masks_edge = _render_raycast_boxes(
        "fixed_cam",
        cam_pos=(0.0, -0.45, 0.13),
        target=(0.0, 0.0, -0.08),
        boxes=[
            {"name": "target", "center": (0.0, 0.0, 0.015), "extents": (0.09, 0.028, 0.030), "color": (215, 110, 35)},
        ],
        width=240,
        height=180,
        fx=280.0,
        fy=280.0,
        camera_role="fixed",
    )
    scene_edge = client.open_scene("trce_edge")
    scene_edge.writer.upsert_robot(robot_spec)
    scene_edge.writer.ingest_frames(
        [frame_edge],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("fixed_cam", mask_bool_hw=masks_edge["target"], entity_id_hint="target", concept_label="target", observed_instance_mask=True),
        ],
    )
    edge_rcpt = scene_edge.queries.propose_contacts(
        entity_id="target",
        contact_mode="antipodal",
        robot_id="bot",
        effector_id="arm",
    )
    assert edge_rcpt.status == "unknown", (edge_rcpt.status, edge_rcpt.reason, edge_rcpt.metrics)
    assert edge_rcpt.best_candidate is None
    assert edge_rcpt.reobservation_hint is not None
    assert edge_rcpt.metrics.get("unknown_cause") == "out_of_camera_fov" or "out_of_camera_fov" in str(edge_rcpt.reason)
    edge_dict = edge_rcpt.to_dict()
    assert edge_dict["approach_clearance"]["decision"] == "unknown"
    assert edge_dict["approach_clearance"]["unknown_cause"] == "out_of_camera_fov"

    # Negative control B: external foreground occluder hiding the pregrasp space above target -> fail-closed unknown!
    frame_occ, masks_occ = _render_raycast_boxes(
        "fixed_cam",
        cam_pos=(0.0, -0.45, 0.25),
        target=(0.0, 0.0, 0.02),
        boxes=[
            {"name": "target", "center": (0.0, 0.0, 0.015), "extents": (0.09, 0.028, 0.030), "color": (215, 110, 35)},
            {"name": "baffle", "center": (0.0, -0.20, 0.16), "extents": (0.30, 0.02, 0.16), "color": (130, 130, 130)},
        ],
        width=240,
        height=180,
        fx=280.0,
        fy=280.0,
        camera_role="fixed",
    )
    scene_occ = client.open_scene("trce_occ")
    scene_occ.writer.upsert_robot(robot_spec)
    scene_occ.writer.ingest_frames(
        [frame_occ],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("fixed_cam", mask_bool_hw=masks_occ["target"], entity_id_hint="target", concept_label="target", observed_instance_mask=True),
        ],
    )
    occ_rcpt = scene_occ.queries.propose_contacts(
        entity_id="target",
        contact_mode="antipodal",
        robot_id="bot",
        effector_id="arm",
    )
    assert occ_rcpt.status in ("unknown", "blocked"), (occ_rcpt.status, occ_rcpt.reason, occ_rcpt.metrics)
    assert occ_rcpt.best_candidate is None

