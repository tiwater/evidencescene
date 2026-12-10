"""Regression & contract tests for es-3c4, es-c8c, and es-u0z.

Covers:
  - es-3c4: nested part-on-container containment (`part_of`/`contained_in`) without false
    `label_ambiguity` (while preserving ambiguity on same-label splits & touching peers),
    2D/3D silhouette shape descriptors with fail-closed `unknown`, and local/HTTP/SHM parity.
  - es-c8c: calibrated multi-exposure registered free-space history under robot self-occlusion
    (SweptPathQuery + WholeArmTrajectoryQuery) with strict invalidation on introduced obstacles,
    blind insertion / scene change, continuity gaps, reset / age expiration, calibration drift,
    uncalibrated pose sources, and duplicate captures.
  - es-u0z: independent-view identity evidence for same-label continuity peers preserving
    `anti_split_3d="annotate"`, excluding derived masks, and contradicting distinct touching peers.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import pytest

from evidencescene import (
    IngestConfig,
    PlaneHint,
    RobotState,
    SceneClient,
    SweptPathQuery,
)
from evidencescene.spatial_runtime import EvidenceSceneRuntime
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    build_volumetric_entity_graph,
)
from evidencescene.volumetric.shape_descriptors import compute_2d_silhouette_shape_descriptors
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneHTTPServer, SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D


def _look_at_world_from_cam(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_world: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build OpenCV (+Z forward, +X right, +Y down) 4x4 world_from_camera SE(3)."""
    p = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    up = np.asarray(up_world, dtype=np.float64)
    z_axis = tgt - p
    z_axis /= float(np.linalg.norm(z_axis))
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= float(np.linalg.norm(y_axis))
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = p
    return T


def _render_scene_boxes_rgbd(
    camera_id: str,
    cam_pos: Sequence[float],
    target: Sequence[float],
    *,
    boxes: Sequence[Mapping[str, Any]] = (),
    capsules: Sequence[Mapping[str, Any]] = (),
    height: int = 120,
    width: int = 160,
    focal_px: float = 150.0,
    plane_z: float = 0.0,
    mount: str = "fixed_world",
    observation_id: str | None = None,
    sensor_clock_id: str = "sim-clk",
    observation_ns: int | None = None,
    pose_source: str = "calibrated_known",
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytic ray-cast calibrated RGB-D frame for axis-aligned/yaw boxes + world capsules."""
    K = np.array(
        [[focal_px, 0.0, width * 0.5], [0.0, focal_px, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    T_wc = _look_at_world_from_cam(cam_pos, target)
    R_wc = T_wc[:3, :3]
    origin = T_wc[:3, 3]

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1)
    dirs_w = dirs_cam @ R_wc.T  # optical z = t along ray since dirs_cam[..., 2] == 1!

    # Plane intersection z = plane_z
    dz = dirs_w[..., 2]
    safe_dz = np.where(np.abs(dz) > 1e-8, dz, 1.0)
    t_plane = np.where(np.abs(dz) > 1e-8, (float(plane_z) - origin[2]) / safe_dz, np.inf)
    t_best = np.where((t_plane > 0.05) & (t_plane < 4.5), t_plane, np.inf)
    rgb = np.full((height, width, 3), 215, dtype=np.uint8)
    owner_idx = np.full((height, width), -1, dtype=np.int32)
    names: list[str] = []

    for b_idx, box in enumerate(boxes):
        names.append(str(box["name"]))
        c = np.asarray(box["center"], dtype=np.float64)
        h_ext = 0.5 * np.asarray(box["extents"], dtype=np.float64)
        yaw = math.radians(float(box.get("yaw_deg", 0.0)))
        cy, sy = math.cos(yaw), math.sin(yaw)
        R_bw = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        orig_loc = R_bw @ (origin - c)
        dir_loc = dirs_w @ R_bw.T

        tmin = np.full((height, width), -np.inf, dtype=np.float64)
        tmax = np.full((height, width), np.inf, dtype=np.float64)
        valid_ray = np.ones((height, width), dtype=bool)
        for ax in range(3):
            d_a = dir_loc[..., ax]
            o_a = orig_loc[ax]
            para = np.abs(d_a) < 1e-9
            valid_ray &= ~(para & ((o_a < -h_ext[ax]) | (o_a > h_ext[ax])))
            safe_d = np.where(para, 1.0, d_a)
            t1 = (-h_ext[ax] - o_a) / safe_d
            t2 = (h_ext[ax] - o_a) / safe_d
            t_lo = np.minimum(t1, t2)
            t_hi = np.maximum(t1, t2)
            tmin = np.where(para, tmin, np.maximum(tmin, t_lo))
            tmax = np.where(para, tmax, np.minimum(tmax, t_hi))
        hit = valid_ray & (tmax >= np.maximum(tmin, 0.05))
        t_hit = np.where(tmin > 0.05, tmin, tmax)
        better = hit & (t_hit < t_best)
        if np.any(better):
            t_best = np.where(better, t_hit, t_best)
            col = tuple(int(v) for v in box.get("color", (180, 70, 70)))
            rgb[better] = col
            owner_idx[better] = b_idx

    # Ray-cast world capsules (exact sphere-swept cylinder approximation via dense spheres along spine)
    base_cap_idx = len(names)
    for c_off, cap in enumerate(capsules):
        cname = str(cap.get("name", f"cap_{c_off}"))
        names.append(cname)
        p0 = np.asarray(cap["p0"], dtype=np.float64)
        p1 = np.asarray(cap["p1"], dtype=np.float64)
        rad = float(cap["radius_m"])
        col = tuple(int(v) for v in cap.get("color", (90, 95, 110)))
        seg_len = float(np.linalg.norm(p1 - p0))
        n_sph = max(2, int(math.ceil(seg_len / max(0.25 * rad, 0.005))) + 1)
        centers = [(1.0 - s) * p0 + s * p1 for s in np.linspace(0.0, 1.0, n_sph)]
        a_quad = np.sum(dirs_w * dirs_w, axis=-1)
        cap_t = np.full((height, width), np.inf, dtype=np.float64)
        for ctr in centers:
            oc = origin - ctr
            b_quad = 2.0 * np.sum(dirs_w * oc[None, None, :], axis=-1)
            c_quad = float(np.dot(oc, oc) - rad * rad)
            disc = b_quad * b_quad - 4.0 * a_quad * c_quad
            ok = disc >= 0.0
            if not np.any(ok):
                continue
            sqrt_d = np.sqrt(np.maximum(disc, 0.0))
            t_s = (-b_quad - sqrt_d) / (2.0 * a_quad)
            hit_s = ok & (t_s > 0.05) & (t_s < cap_t)
            if np.any(hit_s):
                cap_t = np.where(hit_s, t_s, cap_t)
        better = cap_t < t_best
        if np.any(better):
            t_best = np.where(better, cap_t, t_best)
            rgb[better] = col
            owner_idx[better] = base_cap_idx + c_off

    depth_f32 = np.where(np.isfinite(t_best), t_best, np.nan).astype(np.float32)
    masks = {name: (owner_idx == idx) for idx, name in enumerate(names)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_f32,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        camera_convention="opencv",
        mount=mount,
        observation_id=observation_id,
        sensor_clock_id=sensor_clock_id,
        observation_ns=observation_ns,
        pose_source=pose_source,
        min_depth_m=0.05,
        max_depth_m=4.5,
    )
    return frame, masks


def _render_overhead_polygon_scene(
    *,
    shapes: Sequence[Mapping[str, Any]],
    height: int = 240,
    width: int = 320,
    cam_z: float = 0.80,
    focal_px: float = 360.0,
    plane_z: float = 0.0,
    camera_id: str = "cam_top",
    observation_id: str = "poly_obs_1",
    observation_ns: int = 1_000_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Render flat/recessed 2D polygon shapes on an overhead calibrated camera."""
    K = np.array(
        [[focal_px, 0.0, width * 0.5], [0.0, focal_px, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    T_wc = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, float(cam_z)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    depth = np.full((height, width), float(cam_z - plane_z), dtype=np.float32)
    rgb = np.full((height, width, 3), 220, dtype=np.uint8)
    masks: dict[str, np.ndarray] = {}

    for sh in shapes:
        name = str(sh["name"])
        pts_px = np.asarray(sh["polygon_px"], dtype=np.int32).reshape(-1, 1, 2)
        m_u8 = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(m_u8, [pts_px], 255)
        m_bool = m_u8 > 0
        z_top = float(sh.get("z_top_m", 0.03))
        col = tuple(int(v) for v in sh.get("color", (40, 140, 210)))
        depth[m_bool] = float(cam_z - z_top)
        rgb[m_bool] = col
        masks[name] = m_bool

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        camera_convention="opencv",
        mount="fixed_world",
        observation_id=observation_id,
        sensor_clock_id="sim-clk",
        observation_ns=observation_ns,
        min_depth_m=0.05,
        max_depth_m=4.0,
    )
    return frame, masks


def _regular_polygon_px(cx: float, cy: float, radius: float, n_sides: int, rot_deg: float = 0.0) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False) + math.radians(rot_deg)
    return np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)]).astype(np.int32)


def _star_polygon_px(cx: float, cy: float, r_outer: float, r_inner: float, n_points: int = 5) -> np.ndarray:
    pts = []
    for k in range(2 * n_points):
        ang = -0.5 * math.pi + k * math.pi / n_points
        r = r_outer if (k % 2 == 0) else r_inner
        pts.append([cx + r * math.cos(ang), cy + r * math.sin(ang)])
    return np.asarray(pts, dtype=np.int32)


# =============================================================================
# A. es-3c4: Nested part-on-container containment + 2D/3D shape descriptors
# =============================================================================


def test_es_3c4_nested_part_on_parent_vs_same_label_and_touching_peers() -> None:
    """Nested distinct-concept part inside parent emits `part_of` without false ambiguity;
    same-base-label splits and touching side-by-side peers STAY ambiguous."""
    # 1. Positive control: large parent box with a strictly nested recessed star aperture
    box_poly = np.array([[60, 40], [260, 40], [260, 200], [60, 200]], dtype=np.int32)
    slot_poly = _star_polygon_px(160.0, 120.0, r_outer=24.0, r_inner=10.0, n_points=5)
    frame_nested, masks_nested = _render_overhead_polygon_scene(
        shapes=[
            {"name": "sorter_box", "polygon_px": box_poly, "z_top_m": 0.08, "color": (190, 160, 110)},
            {"name": "slot_star", "polygon_px": slot_poly, "z_top_m": 0.065, "color": (45, 45, 50)},
        ],
    )
    rt = EvidenceSceneRuntime("world")
    rt.ingest_frames(
        [frame_nested],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D(
                "cam_top",
                mask_bool_hw=masks_nested["sorter_box"],
                entity_id_hint="sorter_box",
                concept_label="container_box",
                observed_instance_mask=True,
                confidence=0.96,
            ),
            EntityMaskHint2D(
                "cam_top",
                mask_bool_hw=masks_nested["slot_star"],
                entity_id_hint="slot_star",
                concept_label="aperture_slot",
                observed_instance_mask=True,
                confidence=0.91,
            ),
        ],
    )
    ent_out = rt.get_entity_states()
    assert ent_out["ambiguous_entity_ids"] == []
    snap = rt.snapshot()
    slot_st = snap.entity_states_3d["slot_star"]
    box_st = snap.entity_states_3d["sorter_box"]
    assert "sorter_box" in slot_st.part_of
    assert "sorter_box" in slot_st.contained_in
    assert not slot_st.metrics.get("label_ambiguity", False)
    assert not box_st.metrics.get("label_ambiguity", False)
    assert slot_st.mask_confidence == pytest.approx(0.91, abs=1e-3)
    assert "slot_star" in box_st.metrics.get("child_part_ids", [])
    assert any(
        e.subject_id == "slot_star" and e.object_id == "sorter_box" and e.relation == "part_of"
        for e in snap.relation_edges
    )
    assert slot_st.shape_descriptors is not None
    assert slot_st.shape_descriptors["status"] == "verified"
    assert slot_st.shape_descriptors["is_recessed_aperture"] is True
    assert slot_st.shape_descriptors["solidity"] < 0.72
    assert slot_st.shape_descriptors["concavity_defect_count"] >= 4

    # 2. Negative control A: same-base-label nested/overlapping masks MUST stay ambiguous
    rt_same = EvidenceSceneRuntime("world")
    rt_same.ingest_frames(
        [frame_nested],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D(
                "cam_top",
                mask_bool_hw=masks_nested["sorter_box"],
                entity_id_hint="carafe",
                concept_label="carafe",
                observed_instance_mask=True,
            ),
            EntityMaskHint2D(
                "cam_top",
                mask_bool_hw=masks_nested["slot_star"],
                entity_id_hint="carafe_1",
                concept_label="carafe",
                observed_instance_mask=True,
            ),
        ],
    )
    same_out = rt_same.get_entity_states()
    assert set(same_out["ambiguous_entity_ids"]) == {"carafe", "carafe_1"}
    assert rt_same.snapshot().entity_states_3d["carafe_1"].part_of == ()

    # 3. Negative control B: side-by-side touching distinct-concept peers MUST stay ambiguous
    f_touch, m_touch = _render_scene_boxes_rgbd(
        "c0",
        (0.0, -0.30, 0.60),
        (0.0, 0.0, 0.035),
        boxes=[
            {"name": "cube_a", "center": (-0.04, 0.0, 0.035), "extents": (0.08, 0.06, 0.07), "color": (200, 60, 50)},
            {"name": "prism_b", "center": (0.04, 0.0, 0.035), "extents": (0.08, 0.06, 0.07), "color": (60, 180, 70)},
        ],
        observation_id="touch_1",
        observation_ns=1_000_000_000,
    )
    rt_touch = EvidenceSceneRuntime("world")
    rt_touch.ingest_frames(
        [f_touch],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=m_touch["cube_a"], entity_id_hint="cube_a", concept_label="cube"),
            EntityMaskHint2D("c0", mask_bool_hw=m_touch["prism_b"], entity_id_hint="prism_b", concept_label="prism"),
        ],
    )
    touch_out = rt_touch.get_entity_states()
    assert set(touch_out["ambiguous_entity_ids"]) == {"cube_a", "prism_b"}
    assert rt_touch.snapshot().entity_states_3d["cube_a"].part_of == ()
    assert rt_touch.snapshot().entity_states_3d["prism_b"].part_of == ()


def test_es_3c4_2d_3d_shape_descriptors_discriminate_same_color_shapes_and_fail_closed() -> None:
    """Identical-color star, triangle, square, and circle are cleanly discriminated;
    border truncation, exclude_mask overlap, and partial foreground occlusion fail closed."""
    same_color = (55, 130, 210)
    frame, masks = _render_overhead_polygon_scene(
        shapes=[
            {"name": "star_peg", "polygon_px": _star_polygon_px(65, 70, 28, 11, 5), "z_top_m": 0.04, "color": same_color},
            {"name": "tri_peg", "polygon_px": _regular_polygon_px(160, 70, 28, 3, rot_deg=-90), "z_top_m": 0.04, "color": same_color},
            {"name": "sq_peg", "polygon_px": _regular_polygon_px(255, 70, 28, 4, rot_deg=45), "z_top_m": 0.04, "color": same_color},
            {"name": "circ_peg", "polygon_px": _regular_polygon_px(160, 175, 26, 36), "z_top_m": 0.04, "color": same_color},
        ],
    )
    rt = EvidenceSceneRuntime("world")
    rt.ingest_frames(
        [frame],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("cam_top", mask_bool_hw=masks[k], entity_id_hint=k, concept_label="peg", confidence=0.92)
            for k in ("star_peg", "tri_peg", "sq_peg", "circ_peg")
        ],
    )
    st = rt.snapshot().entity_states_3d
    sd_star = st["star_peg"].shape_descriptors
    sd_tri = st["tri_peg"].shape_descriptors
    sd_sq = st["sq_peg"].shape_descriptors
    sd_circ = st["circ_peg"].shape_descriptors
    for sd in (sd_star, sd_tri, sd_sq, sd_circ):
        assert sd is not None and sd["status"] == "verified"
        assert sd["mask_confidence"] == pytest.approx(0.92, abs=1e-3)
        assert "xy_solidity_3d" in sd and "xy_circularity_3d" in sd and "xy_compactness_3d" in sd

    assert sd_star["solidity"] < 0.72
    assert sd_tri["solidity"] > 0.90
    assert sd_sq["solidity"] > 0.90
    assert sd_circ["solidity"] > 0.93
    assert sd_star["concavity_defect_count"] >= 4
    assert sd_circ["concavity_defect_count"] == 0
    assert sd_circ["circularity"] > sd_sq["circularity"] > sd_tri["circularity"]
    assert sd_tri["approx_vertex_count"] == 3
    assert sd_sq["approx_vertex_count"] == 4
    assert sd_star["xy_solidity_3d"] < sd_circ["xy_solidity_3d"]

    # Fail-closed controls on compute_2d_silhouette_shape_descriptors
    view = CalibratedViewAdapter.from_calibrated_frame(frame)
    # 1. Border-truncated silhouette -> unknown
    trunc_mask = np.zeros((240, 320), dtype=bool)
    trunc_mask[100:150, 0:40] = True
    sd_trunc = compute_2d_silhouette_shape_descriptors(trunc_mask, view=view)
    assert sd_trunc["status"] == "unknown" and sd_trunc["reason"] == "silhouette_truncated_at_image_border"

    # 2. exclude_mask overlap -> unknown
    excl = np.zeros((240, 320), dtype=bool)
    excl[55:85, 145:175] = True
    view_excl = CalibratedViewAdapter(
        camera_id=view.camera_id,
        rgb_u8=view.rgb_u8,
        depth_m=view.depth_m,
        intrinsics_3x3=view.intrinsics_3x3,
        world_from_camera_4x4=view.world_from_camera_4x4,
        exclude_mask=excl,
    )
    sd_excl = compute_2d_silhouette_shape_descriptors(masks["tri_peg"], view=view_excl)
    assert sd_excl["status"] == "unknown" and sd_excl["reason"] == "silhouette_occluded_by_exclude_mask"

    # 3. Partial foreground depth occluder covering one side of the square (visible mask cropped at occluder) -> unknown
    dep_occ = view.depth_m.copy()
    dep_occ[40:100, 225:255] = 0.45  # closer foreground bar blocking left half of sq_peg (0.76 m)
    vis_sq_mask = masks["sq_peg"] & (dep_occ > 0.60)
    view_occ = CalibratedViewAdapter(
        camera_id=view.camera_id,
        rgb_u8=view.rgb_u8,
        depth_m=dep_occ,
        intrinsics_3x3=view.intrinsics_3x3,
        world_from_camera_4x4=view.world_from_camera_4x4,
    )
    sd_occ = compute_2d_silhouette_shape_descriptors(vis_sq_mask, view=view_occ)
    assert sd_occ["status"] == "unknown" and sd_occ["reason"] == "silhouette_occluded_by_foreground"


def test_es_3c4_wire_parity_local_http_json_and_http_shm() -> None:
    """New ObjectState3D & RoiObservationReceipt shape/containment fields survive local, HTTP, and HTTP+SHM."""
    box_poly = np.array([[60, 40], [260, 40], [260, 200], [60, 200]], dtype=np.int32)
    slot_poly = _star_polygon_px(160.0, 120.0, r_outer=24.0, r_inner=10.0, n_points=5)
    frame, masks = _render_overhead_polygon_scene(
        shapes=[
            {"name": "sorter_box", "polygon_px": box_poly, "z_top_m": 0.08, "color": (190, 160, 110)},
            {"name": "slot_star", "polygon_px": slot_poly, "z_top_m": 0.065, "color": (45, 45, 50)},
        ],
    )
    hints = [
        EntityMaskHint2D(
            "cam_top",
            mask_bool_hw=masks["sorter_box"],
            entity_id_hint="sorter_box",
            concept_label="container_box",
            observed_instance_mask=True,
            confidence=0.95,
        ),
        EntityMaskHint2D(
            "cam_top",
            mask_bool_hw=masks["slot_star"],
            entity_id_hint="slot_star",
            concept_label="aperture_slot",
            observed_instance_mask=True,
            confidence=0.88,
        ),
    ]

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        modes = [
            ("local", SceneClient.in_process(service)),
            ("http_bin", SceneClient.connect(server.url, use_shm=False)),
            ("http_shm", SceneClient.connect(server.url, use_shm=True)),
        ]
        snapshots: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for mode_name, client in modes:
            try:
                sc = client.open_scene(f"wire_es3c4_{mode_name}")
                sc.writer.ingest_frames(
                    [frame],
                    config=IngestConfig(clock_id="sim-clk", observation_ns=1_000_000_000, stride=1),
                    plane_hint=PlaneHint.horizontal(0.0),
                    mask_hints=hints,
                )
                ents = sc.queries.entities()
                assert ents.ambiguous_entity_ids == ()
                slot_d = ents.entity_states_3d["slot_star"]
                assert slot_d["part_of"] == ["sorter_box"]
                assert slot_d["mask_confidence"] == pytest.approx(0.88, abs=1e-3)
                assert slot_d["shape_descriptors"]["status"] == "verified"
                assert slot_d["shape_descriptors"]["is_recessed_aperture"] is True
                assert slot_d["shape_descriptors"]["solidity"] < 0.72

                slot_bbox = slot_d["projected_bboxes_by_cam"]["cam_top"]
                roi = sc.queries.observe_roi("cam_top", bbox_px=slot_bbox, include_rgb_crop=False)
                assert roi.shape_descriptors is not None
                assert roi.shape_descriptors["status"] == "verified"
                assert roi.shape_descriptors["concavity_defect_count"] >= 4
                slot_roi_e = next(e for e in roi.entities_in_roi if e["entity_id"] == "slot_star")
                assert slot_roi_e["part_of"] == ["sorter_box"]
                assert slot_roi_e["shape_descriptors"]["status"] == "verified"
                snapshots[mode_name] = (slot_d["shape_descriptors"], dict(roi.shape_descriptors))
            finally:
                client.close()

        assert snapshots["http_bin"] == snapshots["local"]
        assert snapshots["http_shm"] == snapshots["local"]


# =============================================================================
# B. es-c8c: Calibrated multi-exposure registered free-space history
# =============================================================================


def _make_es_c8c_exposures(
    *,
    extra_boxes_exp2: Sequence[Mapping[str, Any]] = (),
    cam2_pos: Sequence[float] = (0.0, 0.0, 1.15),
    obs_id_1: str = "exp_1",
    obs_id_2: str = "exp_2",
    t1_ns: int = 100_000_000,
    t2_ns: int = 150_000_000,
    pose_source_2: str = "calibrated_known",
    use_robot_surface_ref: bool = False,
) -> tuple[CalibratedRGBDFrame, CalibratedRGBDFrame, tuple[Capsule3D, ...], tuple[Capsule3D, ...]]:
    """Build Exposure 1 (clear workspace, retracted arm) and Exposure 2 (arm shadowing corridor)."""
    cam1_pos = (0.0, 0.0, 1.15)
    target = (0.0, 0.0, 0.0)
    cap1_spec = {"name": "arm", "p0": (-0.34, 0.0, 0.24), "p1": (-0.24, 0.0, 0.24), "radius_m": 0.032, "color": (85, 90, 105)}
    cap2_spec = {"name": "arm", "p0": (-0.11, 0.0, 0.24), "p1": (0.11, 0.0, 0.24), "radius_m": 0.036, "color": (85, 90, 105)}
    caps1 = (Capsule3D(cap1_spec["p0"], cap1_spec["p1"], cap1_spec["radius_m"]),)
    caps2 = (Capsule3D(cap2_spec["p0"], cap2_spec["p1"], cap2_spec["radius_m"]),)

    f1, m1 = _render_scene_boxes_rgbd(
        "cam_top",
        cam1_pos,
        target,
        capsules=[cap1_spec],
        observation_id=obs_id_1,
        sensor_clock_id="sim-clk",
        observation_ns=t1_ns,
    )
    f2, m2 = _render_scene_boxes_rgbd(
        "cam_top",
        cam2_pos,
        target,
        boxes=extra_boxes_exp2,
        capsules=[cap2_spec],
        observation_id=obs_id_2,
        sensor_clock_id="sim-clk",
        observation_ns=t2_ns,
        pose_source=pose_source_2,
    )
    if use_robot_surface_ref:
        def _attach_ref(fr: CalibratedRGBDFrame, mask: np.ndarray) -> CalibratedRGBDFrame:
            ref_depth = np.where(mask, fr.depth_m, np.nan).astype(np.float32)
            ref_frame = CalibratedRGBDFrame(
                camera_id=fr.camera_id,
                rgb_u8=fr.rgb_u8,
                depth_m=ref_depth,
                intrinsics_3x3=fr.intrinsics_3x3,
                world_from_camera_4x4=fr.world_from_camera_4x4,
                camera_convention="opencv",
                mount=fr.mount,
                observation_id=fr.observation_id,
                sensor_clock_id=fr.sensor_clock_id,
                observation_ns=fr.observation_ns,
                pose_source=fr.pose_source,
                min_depth_m=fr.min_depth_m,
                max_depth_m=fr.max_depth_m,
            )
            return fr.with_robot_depth_reference(ref_frame, robot_id="arm", effector_id="left")

        f1 = _attach_ref(f1, m1["arm"])
        f2 = _attach_ref(f2, m2["arm"])
    return f1, f2, caps1, caps2


@pytest.mark.parametrize("use_surface_ref", [False, True])
def test_es_c8c_paired_same_registration_history_certifies_self_occluded_swept_and_whole_arm(
    use_surface_ref: bool,
) -> None:
    """Unchanged static scene + calibrated paired exposures certify robot self-occluded
    launch volume as `clear` (both SweptPath & WholeArm), while single exposure stays `unknown`."""
    f1, f2, caps1, caps2 = _make_es_c8c_exposures(use_robot_surface_ref=use_surface_ref)
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.025), radius_m=0.014)
    # Corridor lies at z=0.09 directly beneath the arm shadow at z=0.24 (outside arm capsule!)
    path = [(-0.07, 0.0, 0.09), (0.07, 0.0, 0.09)]
    wa_frames = [
        [Capsule3D((-0.07, 0.0, 0.09), (-0.05, 0.0, 0.11), radius_m=0.014)],
        [Capsule3D((0.05, 0.0, 0.09), (0.07, 0.0, 0.11), radius_m=0.014)],
    ]
    ingest_caps1 = None if use_surface_ref else caps1
    ingest_caps2 = None if use_surface_ref else caps2

    # 1. Single-exposure control: Exposure 2 alone MUST remain honest unknown (robot_self_occlusion)
    rt_single = EvidenceSceneRuntime("world")
    rt_single.ingest_frames(
        [f2],
        clock_id="sim-clk",
        observation_ns=150_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        robot_link_capsules_world=ingest_caps2,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    v_single_sw = rt_single.check_swept_clearance(
        path,
        tool_cap,
        robot_id="arm" if use_surface_ref else None,
        effector_id="left" if use_surface_ref else None,
        robot_link_capsules_world=ingest_caps2,
    )
    assert v_single_sw.decision == "unknown"
    assert v_single_sw.unknown_cause == "robot_self_occlusion"
    assert v_single_sw.metrics["history_free_probes"] == 0

    v_single_wa = rt_single.check_whole_arm_clearance(
        wa_frames,
        robot_link_capsules_world=ingest_caps2,
    )
    assert v_single_wa.decision == "unknown"
    assert v_single_wa.unknown_cause == "robot_self_occlusion"

    # 2. Paired Exposure 1 -> Exposure 2: unchanged static scene certifies self-occluded probes clear!
    rt_pair = EvidenceSceneRuntime("world")
    rt_pair.ingest_frames(
        [f1],
        clock_id="sim-clk",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        robot_link_capsules_world=ingest_caps1,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    rt_pair.ingest_frames(
        [f2],
        clock_id="sim-clk",
        observation_ns=150_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        robot_link_capsules_world=ingest_caps2,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    v_pair_sw = rt_pair.check_swept_clearance(
        path,
        tool_cap,
        robot_id="arm" if use_surface_ref else None,
        effector_id="left" if use_surface_ref else None,
        robot_link_capsules_world=ingest_caps2,
    )
    assert v_pair_sw.decision == "clear"
    assert v_pair_sw.metrics["used_registered_free_history"] is True
    assert v_pair_sw.metrics["history_free_probes"] > 0
    assert "exp_1" in v_pair_sw.metrics["history_source_observation_ids"]

    v_pair_wa = rt_pair.check_whole_arm_clearance(
        wa_frames,
        robot_link_capsules_world=ingest_caps2,
    )
    assert v_pair_wa.decision == "clear"
    assert v_pair_wa.metrics["used_registered_free_history"] is True
    assert v_pair_wa.metrics["history_free_probes"] > 0
    assert "exp_1" in v_pair_wa.metrics["history_source_observation_ids"]


def test_es_c8c_negative_controls_obstacle_scene_change_gap_reset_drift_and_duplicates() -> None:
    """Every safety/epistemic invalidation control MUST reject or purge registered free history."""
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.025), radius_m=0.014)
    path = [(-0.07, 0.0, 0.09), (0.07, 0.0, 0.09)]

    def _run_pair(
        f1: CalibratedRGBDFrame,
        f2: CalibratedRGBDFrame,
        caps1: tuple[Capsule3D, ...],
        caps2: tuple[Capsule3D, ...],
        *,
        t1_ns: int = 100_000_000,
        t2_ns: int = 150_000_000,
        do_reset: bool = False,
        invalidate_flag: bool = False,
    ):
        rt = EvidenceSceneRuntime("world")
        rt.ingest_frames(
            [f1],
            clock_id="sim-clk",
            observation_ns=t1_ns,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            robot_link_capsules_world=caps1,
            enable_entity_graph=False,
            enable_clearance_field=True,
        )
        if do_reset:
            rt.reset()
        rt.ingest_frames(
            [f2],
            clock_id="sim-clk",
            observation_ns=t2_ns,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            robot_link_capsules_world=caps2,
            enable_entity_graph=False,
            enable_clearance_field=True,
            invalidate_free_history=invalidate_flag,
        )
        return rt.check_swept_clearance(path, tool_cap, robot_link_capsules_world=caps2)

    # (a) Introduced obstacle protruding into visible swept corridor -> BLOCKED (external obstacle veto!)
    f1, f2, c1, c2 = _make_es_c8c_exposures(
        extra_boxes_exp2=[
            {"name": "intruder_bar", "center": (0.20, 0.0, 0.0525), "extents": (0.08, 0.08, 0.105), "color": (210, 40, 40)},
        ],
    )
    v_obs = _run_pair(f1, f2, c1, c2)
    assert v_obs.decision == "unknown"  # arm still self-occludes [-0.07..+0.07] AND scene_change_detected purged history!
    # Extending path into the visible intruder_bar MUST return blocked (strict blocked > unknown priority)!
    rt_blk = EvidenceSceneRuntime("world")
    rt_blk.ingest_frames(
        [f1],
        clock_id="sim-clk",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        robot_link_capsules_world=c1,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    rt_blk.ingest_frames(
        [f2],
        clock_id="sim-clk",
        observation_ns=150_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        robot_link_capsules_world=c2,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    v_blk = rt_blk.check_swept_clearance([(-0.07, 0.0, 0.09), (0.20, 0.0, 0.09)], tool_cap, robot_link_capsules_world=c2)
    assert v_blk.decision == "blocked"

    # (b) Blind insertion / scene change elsewhere in cell -> history PURGED, stays unknown!
    f1, f2, c1, c2 = _make_es_c8c_exposures(
        extra_boxes_exp2=[
            {"name": "inserted_workpiece", "center": (0.24, 0.16, 0.04), "extents": (0.08, 0.08, 0.08), "color": (50, 170, 80)},
        ],
    )
    v_blind = _run_pair(f1, f2, c1, c2)
    assert v_blind.decision == "unknown"
    assert v_blind.metrics["history_free_probes"] == 0
    assert v_blind.metrics["history_invalidations"].get("cam_top") == "scene_change_detected"

    # (c) Unmonitored continuity gap (> 500 ms) -> history PURGED, stays unknown!
    f1, f2, c1, c2 = _make_es_c8c_exposures(t1_ns=100_000_000, t2_ns=1_200_000_000)
    v_gap = _run_pair(f1, f2, c1, c2, t1_ns=100_000_000, t2_ns=1_200_000_000)
    assert v_gap.decision == "unknown"
    assert v_gap.metrics["history_free_probes"] == 0
    assert v_gap.metrics["history_invalidations"].get("cam_top") == "continuity_gap_exceeded"

    # (d) Explicit invalidation via IngestConfig(invalidate_free_history=True) over SceneClient -> unknown!
    f1, f2, c1, c2 = _make_es_c8c_exposures()
    service = SceneService()
    client = SceneClient.in_process(service)
    try:
        sc = client.open_scene("c8c_explicit_inv")
        sc.writer.ingest_frames(
            [f1],
            config=IngestConfig(clock_id="sim-clk", observation_ns=100_000_000, stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
            robot_state=RobotState(robot_id="default", link_capsules_world=c1),
        )
        sc.writer.ingest_frames(
            [f2],
            config=IngestConfig(
                clock_id="sim-clk",
                observation_ns=150_000_000,
                stride=1,
                enable_entity_graph=False,
                invalidate_free_history=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            robot_state=RobotState(robot_id="default", link_capsules_world=c2),
        )
        rec = sc.queries.check_clearance(SweptPathQuery(waypoints=path, tool_capsule=tool_cap))
        assert rec.status == "unknown"
        assert rec.metrics["history_free_probes"] == 0
        assert rec.metrics["history_invalidations"].get("cam_top") == "explicit_invalidation"
    finally:
        client.close()

    # (e) Reset purges history -> unknown!
    f1, f2, c1, c2 = _make_es_c8c_exposures()
    v_rst = _run_pair(f1, f2, c1, c2, do_reset=True)
    assert v_rst.decision == "unknown"
    assert v_rst.metrics["history_free_probes"] == 0

    # (f) Calibration drift (6 mm camera translation) -> history PURGED, unknown!
    f1, f2, c1, c2 = _make_es_c8c_exposures(cam2_pos=(0.006, 0.0, 1.15))
    v_drift = _run_pair(f1, f2, c1, c2)
    assert v_drift.decision == "unknown"
    assert v_drift.metrics["history_free_probes"] == 0
    assert v_drift.metrics["history_invalidations"].get("cam_top") == "calibration_drift"

    # (f2) Uncalibrated pose_source -> history PURGED, unknown!
    from evidencescene.volumetric.clearance_field import VolumetricClearanceField

    f1_u, f2_u, c1_u, c2_u = _make_es_c8c_exposures(pose_source_2="noisy_odometry")
    cf_u = VolumetricClearanceField()
    cf_u.integrate_views([CalibratedViewAdapter.from_calibrated_frame(f1_u)], stride=1, robot_link_capsules_world=c1_u)
    cf_u.integrate_views([CalibratedViewAdapter.from_calibrated_frame(f2_u)], stride=1, robot_link_capsules_world=c2_u)
    v_uncal = cf_u.check_swept_clearance(path, tool_cap, robot_link_capsules_world=c2_u)
    assert v_uncal.decision == "unknown"
    assert v_uncal.metrics["history_free_probes"] == 0
    assert v_uncal.metrics["history_invalidations"].get("cam_top") == "uncalibrated_pose_source"

    # (f3) External non-robot occluder hovering above corridor (not in robot geometry) -> NEVER certified clear!
    f1_ext, _ = _render_scene_boxes_rgbd(
        "cam_top", (0.0, 0.0, 1.15), (0.0, 0.0, 0.0), observation_id="ext_1", sensor_clock_id="sim-clk", observation_ns=100_000_000
    )
    f2_ext, _ = _render_scene_boxes_rgbd(
        "cam_top",
        (0.0, 0.0, 1.15),
        (0.0, 0.0, 0.0),
        boxes=[{"name": "ext_shelf", "center": (0.0, 0.0, 0.24), "extents": (0.24, 0.10, 0.04), "color": (130, 110, 90)}],
        observation_id="ext_2",
        sensor_clock_id="sim-clk",
        observation_ns=150_000_000,
    )
    v_ext = _run_pair(f1_ext, f2_ext, (), ())
    assert v_ext.decision == "unknown"
    assert v_ext.unknown_cause == "foreground_occlusion"
    assert v_ext.metrics["history_free_probes"] == 0

    # (g) Duplicate capture (identical observation_id) -> rejected, unknown!
    f1, f2, c1, c2 = _make_es_c8c_exposures(obs_id_1="rgbd_2_head_cam", obs_id_2="rgbd_2_head_cam")
    v_dup = _run_pair(f1, f2, c1, c2)
    assert v_dup.decision == "unknown"
    assert v_dup.metrics["history_free_probes"] == 0
    assert v_dup.metrics["history_invalidations"].get("cam_top") == "duplicate_capture"

    # (h) Age expiration (> 3.0 s across continuous 400 ms steps) -> expired, unknown!
    rt_age = EvidenceSceneRuntime("world")
    f1_a, _, c1_a, _ = _make_es_c8c_exposures(obs_id_1="age_0", t1_ns=0)
    rt_age.ingest_frames(
        [f1_a],
        clock_id="sim-clk",
        observation_ns=0,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        robot_link_capsules_world=c1_a,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    # 9 continuous steps of 400 ms (0.4 s .. 3.6 s) with arm moving slightly over the corridor
    for k in range(1, 10):
        tk = k * 400_000_000
        dx = 0.004 * (k % 2)
        cap_k = {"name": "arm", "p0": (-0.11 + dx, 0.0, 0.24), "p1": (0.11 + dx, 0.0, 0.24), "radius_m": 0.036, "color": (85, 90, 105)}
        fk, _ = _render_scene_boxes_rgbd(
            "cam_top",
            (0.0, 0.0, 1.15),
            (0.0, 0.0, 0.0),
            capsules=[cap_k],
            observation_id=f"age_{k}",
            sensor_clock_id="sim-clk",
            observation_ns=tk,
        )
        ck = (Capsule3D(cap_k["p0"], cap_k["p1"], cap_k["radius_m"]),)
        rt_age.ingest_frames(
            [fk],
            clock_id="sim-clk",
            observation_ns=tk,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            robot_link_capsules_world=ck,
            enable_entity_graph=False,
            enable_clearance_field=True,
        )
    v_age = rt_age.check_swept_clearance(path, tool_cap, robot_link_capsules_world=ck)
    assert v_age.decision == "unknown"
    assert v_age.metrics["history_free_probes"] == 0


# =============================================================================
# C. es-u0z: Independent-view identity evidence for same-label continuity peers
# =============================================================================


def test_es_u0z_uncorroborated_derived_only_and_colocated_stay_unknown_with_hints() -> None:
    """Single-camera same-label split with non-detecting, derived-only, occluded, OOF,
    colocated, or unsynced peer views preserves `anti_split_3d='annotate'` and `unknown_uncorroborated`."""
    boxes = [
        {"name": "vessel", "center": (0.0, 0.0, 0.045), "extents": (0.12, 0.07, 0.09), "color": (195, 70, 55)},
        # Occluder sitting strictly between cam_occ (y=+0.45) and vessel (y=0.0)
        {"name": "wall_occ", "center": (0.0, 0.20, 0.14), "extents": (0.34, 0.04, 0.28), "color": (120, 120, 130)},
    ]
    f_ov, m_ov = _render_scene_boxes_rgbd(
        "cam_overview", (-0.22, -0.36, 0.58), (0.0, 0.0, 0.045), boxes=boxes, observation_id="ov_1", observation_ns=1_000_000_000
    )
    f_head, m_head = _render_scene_boxes_rgbd(
        "cam_head", (0.0, -0.40, 0.68), (0.0, 0.0, 0.045), boxes=boxes, observation_id="hd_1", observation_ns=1_000_000_000
    )
    f_wrist, _ = _render_scene_boxes_rgbd(
        "cam_wrist", (0.24, -0.34, 0.56), (0.0, 0.0, 0.045), boxes=boxes, mount="wrist", observation_id="wr_1", observation_ns=1_000_000_000
    )
    f_occ, _ = _render_scene_boxes_rgbd(
        "cam_occ", (0.0, 0.46, 0.16), (0.0, 0.0, 0.045), boxes=boxes, observation_id="oc_1", observation_ns=1_000_000_000
    )
    f_oof, _ = _render_scene_boxes_rgbd(
        "cam_oof", (2.0, 2.0, 0.80), (3.0, 3.0, 0.0), boxes=boxes, observation_id="of_1", observation_ns=1_000_000_000
    )

    # Split cam_overview's single vessel mask into two overlapping same-label halves!
    ys, xs = np.nonzero(m_ov["vessel"])
    x_mid = int(np.median(xs))
    left_half = m_ov["vessel"] & (np.arange(m_ov["vessel"].shape[1])[None, :] <= x_mid + 3)
    right_half = m_ov["vessel"] & (np.arange(m_ov["vessel"].shape[1])[None, :] >= x_mid - 3)
    base_split_hints = [
        EntityMaskHint2D(
            "cam_overview",
            mask_bool_hw=left_half,
            entity_id_hint="vessel",
            concept_label="vessel",
            observed_instance_mask=True,
        ),
        EntityMaskHint2D(
            "cam_overview",
            mask_bool_hw=right_half,
            entity_id_hint="vessel_1",
            concept_label="vessel",
            observed_instance_mask=True,
        ),
    ]

    # Case 1 (no direct masks on other views) + Case 2 (spatial_prompt) + Case 3 (projected_text_crop)
    for deriv in (None, "spatial_prompt", "projected_text_crop"):
        hints = list(base_split_hints)
        if deriv is not None:
            hints.append(
                EntityMaskHint2D(
                    "cam_head",
                    mask_bool_hw=m_head["vessel"],
                    entity_id_hint="vessel",
                    concept_label="vessel",
                    observed_instance_mask=False,
                    mask_derivation=deriv,
                )
            )
        rt = EvidenceSceneRuntime("world")
        rt.ingest_frames(
            [f_ov, f_head, f_wrist, f_occ, f_oof],
            clock_id="sim-clk",
            observation_ns=1_000_000_000,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=hints,
        )
        ents = rt.get_entity_states()
        assert {"vessel", "vessel_1"}.issubset(set(ents["ambiguous_entity_ids"]))
        st_v = rt.snapshot().entity_states_3d["vessel"]
        assert st_v.metrics["label_ambiguity"] is True
        assert st_v.concept_label is None
        id_ev = st_v.metrics["identity_evidence"]
        assert id_ev["status"] == "unknown_uncorroborated"
        assert id_ev["anti_split_mode"] == "annotate"
        assert id_ev["same_concept_label"] is True
        assert id_ev["conflicting_cameras"] == ["cam_overview"]
        assert id_ev["independent_corroborating_cameras"] == []
        cv = id_ev["cross_view_depth_support"]
        assert cv["cam_head"]["subject_depth_consistent_samples"] >= 16
        assert cv["cam_occ"]["view_visibility"] == "occluded"
        assert cv["cam_oof"]["view_visibility"] == "out_of_fov"
        if deriv is not None:
            assert id_ev["derived_masks_excluded_from_identity"] is True
            assert "cam_head" in id_ev["derived_mask_cameras"]
            assert cv["cam_head"]["corroboration_verdict"] == "uncorroborated_derived_only"
        else:
            assert cv["cam_head"]["corroboration_verdict"] == "uncorroborated_no_direct_mask"
        hint = id_ev["actionable_viewpoint_hint"]
        assert hint is not None
        assert "cam_wrist" in hint["unoccluded_non_detecting_cameras"]
        assert "cam_occ" in hint["occluded_cameras"]
        assert "cam_oof" in hint["out_of_fov_cameras"]
        assert hint["camera_repositioning_supported"] is True
        assert hint["recommended_camera_id"] == "cam_wrist"

    # Case 4: Fixed cameras only -> camera_repositioning_supported=False, recommended_viewpoint_xyz_m=None
    rt_fix = EvidenceSceneRuntime("world")
    rt_fix.ingest_frames(
        [f_ov, f_head],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=base_split_hints,
    )
    hint_fix = rt_fix.snapshot().entity_states_3d["vessel"].metrics["identity_evidence"]["actionable_viewpoint_hint"]
    assert hint_fix["camera_repositioning_supported"] is False
    assert hint_fix["recommended_viewpoint_xyz_m"] is None

    # Case 5: Colocated (< 2 cm baseline) OR unsynchronized (> 100 ms skew) direct mask MUST NOT corroborate!
    f_coloc, m_coloc = _render_scene_boxes_rgbd(
        "cam_coloc", (-0.215, -0.36, 0.58), (0.0, 0.0, 0.045), boxes=boxes, observation_id="co_1", observation_ns=1_000_000_000
    )
    f_unsync, m_unsync = _render_scene_boxes_rgbd(
        "cam_unsync", (0.24, -0.34, 0.56), (0.0, 0.0, 0.045), boxes=boxes, observation_id="un_1", observation_ns=1_500_000_000
    )
    res_direct = build_volumetric_entity_graph(
        [
            CalibratedViewAdapter.from_calibrated_frame(f_ov),
            CalibratedViewAdapter.from_calibrated_frame(f_coloc),
            CalibratedViewAdapter.from_calibrated_frame(f_unsync),
        ],
        mask_hints=[
            *base_split_hints,
            EntityMaskHint2D(
                "cam_coloc",
                mask_bool_hw=m_coloc["vessel"],
                entity_id_hint="vessel",
                concept_label="vessel",
                observed_instance_mask=True,
            ),
            EntityMaskHint2D(
                "cam_unsync",
                mask_bool_hw=m_unsync["vessel"],
                entity_id_hint="vessel",
                concept_label="vessel",
                observed_instance_mask=True,
            ),
        ],
        support_plane_z_m=0.0,
        stride=1,
    )
    id_cu = res_direct.entity_states_3d["vessel"].metrics["identity_evidence"]
    assert id_cu["status"] == "unknown_uncorroborated"
    assert id_cu["independent_corroborating_cameras"] == []
    assert id_cu["cross_view_depth_support"]["cam_coloc"]["corroboration_verdict"] == "uncorroborated_colocated_or_unsynced"
    assert id_cu["cross_view_depth_support"]["cam_unsync"]["corroboration_verdict"] == "uncorroborated_colocated_or_unsynced"


def test_es_u0z_independent_view_confirms_single_entity_and_touching_distinct_contradicts() -> None:
    """Independent calibrated direct mask covering both halves confirms single entity (preserving
    `anti_split_3d='annotate'`), while genuinely distinct touching peers are contradicted."""
    # 1. Positive control: single vessel split in cam_overview, unified direct mask in independent cam_side
    single_boxes = [
        {"name": "vessel", "center": (0.0, 0.0, 0.045), "extents": (0.12, 0.07, 0.09), "color": (195, 70, 55)},
    ]
    f_ov, m_ov = _render_scene_boxes_rgbd(
        "cam_overview", (-0.22, -0.36, 0.58), (0.0, 0.0, 0.045), boxes=single_boxes, observation_id="ov_1", observation_ns=1_000_000_000
    )
    f_side, m_side = _render_scene_boxes_rgbd(
        "cam_side", (0.24, -0.34, 0.56), (0.0, 0.0, 0.045), boxes=single_boxes, observation_id="sd_1", observation_ns=1_000_000_000
    )
    ys, xs = np.nonzero(m_ov["vessel"])
    x_mid = int(np.median(xs))
    left_half = m_ov["vessel"] & (np.arange(m_ov["vessel"].shape[1])[None, :] <= x_mid + 3)
    right_half = m_ov["vessel"] & (np.arange(m_ov["vessel"].shape[1])[None, :] >= x_mid - 3)

    rt_pos = EvidenceSceneRuntime("world")
    rt_pos.ingest_frames(
        [f_ov, f_side],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D(
                "cam_overview",
                mask_bool_hw=left_half,
                entity_id_hint="vessel",
                concept_label="vessel",
                observed_instance_mask=True,
            ),
            EntityMaskHint2D(
                "cam_overview",
                mask_bool_hw=right_half,
                entity_id_hint="vessel_1",
                concept_label="vessel",
                observed_instance_mask=True,
            ),
            EntityMaskHint2D(
                "cam_side",
                mask_bool_hw=m_side["vessel"],
                entity_id_hint="vessel",
                concept_label="vessel",
                observed_instance_mask=True,
            ),
        ],
    )
    snap_pos = rt_pos.snapshot()
    # Preserve anti_split_3d="annotate": BOTH peers remain distinct & flagged ambiguous
    assert {"vessel", "vessel_1"}.issubset(set(snap_pos.entity_states_3d.keys()))
    for eid in ("vessel", "vessel_1"):
        st = snap_pos.entity_states_3d[eid]
        assert st.metrics["label_ambiguity"] is True
        id_ev = st.metrics["identity_evidence"]
        assert id_ev["status"] == "confirmed_single_entity_independent_view"
        assert id_ev["independent_corroborating_cameras"] == ["cam_side"]
        assert id_ev["independent_contradicting_cameras"] == []
        assert id_ev["actionable_viewpoint_hint"] is None
        side_cv = id_ev["cross_view_depth_support"]["cam_side"]
        assert side_cv["single_mask_subject_coverage"] >= 0.85
        assert side_cv["single_mask_peer_coverage"] >= 0.85

    # 2. Negative control A: two touching distinct same-label blocks detected as 2 instances in BOTH views
    touch_boxes = [
        {"name": "block", "center": (-0.04, 0.0, 0.035), "extents": (0.08, 0.06, 0.07), "color": (210, 60, 50)},
        {"name": "block_1", "center": (0.04, 0.0, 0.035), "extents": (0.08, 0.06, 0.07), "color": (50, 185, 75)},
    ]
    ft_a, mt_a = _render_scene_boxes_rgbd(
        "c0", (-0.18, -0.34, 0.58), (0.0, 0.0, 0.035), boxes=touch_boxes, observation_id="ta_1", observation_ns=1_000_000_000
    )
    ft_b, mt_b = _render_scene_boxes_rgbd(
        "c1", (0.18, -0.34, 0.58), (0.0, 0.0, 0.035), boxes=touch_boxes, observation_id="tb_1", observation_ns=1_000_000_000
    )
    rt_neg_two = EvidenceSceneRuntime("world")
    rt_neg_two.ingest_frames(
        [ft_a, ft_b],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=mt_a["block"], entity_id_hint="block", concept_label="block", observed_instance_mask=True),
            EntityMaskHint2D("c0", mask_bool_hw=mt_a["block_1"], entity_id_hint="block_1", concept_label="block", observed_instance_mask=True),
            EntityMaskHint2D("c1", mask_bool_hw=mt_b["block"], entity_id_hint="block", concept_label="block", observed_instance_mask=True),
            EntityMaskHint2D("c1", mask_bool_hw=mt_b["block_1"], entity_id_hint="block_1", concept_label="block", observed_instance_mask=True),
        ],
    )
    id_neg_two = rt_neg_two.snapshot().entity_states_3d["block"].metrics["identity_evidence"]
    assert id_neg_two["status"] == "contradicted_distinct_peers"
    assert id_neg_two["independent_corroborating_cameras"] == []
    assert set(id_neg_two["independent_contradicting_cameras"]) == {"c0", "c1"}

    # 3. Negative control B: c1 only detects `block` while depth-consistently seeing `block_1` outside its mask
    rt_neg_one = EvidenceSceneRuntime("world")
    rt_neg_one.ingest_frames(
        [ft_a, ft_b],
        clock_id="sim-clk",
        observation_ns=1_000_000_000,
        stride=1,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D("c0", mask_bool_hw=mt_a["block"], entity_id_hint="block", concept_label="block", observed_instance_mask=True),
            EntityMaskHint2D("c0", mask_bool_hw=mt_a["block_1"], entity_id_hint="block_1", concept_label="block", observed_instance_mask=True),
            EntityMaskHint2D("c1", mask_bool_hw=mt_b["block"], entity_id_hint="block", concept_label="block", observed_instance_mask=True),
        ],
    )
    id_neg_one = rt_neg_one.snapshot().entity_states_3d["block"].metrics["identity_evidence"]
    assert id_neg_one["status"] == "contradicted_distinct_peers"
    assert id_neg_one["independent_corroborating_cameras"] == []
    assert "c1" in id_neg_one["independent_contradicting_cameras"]


def test_dominant_color_from_lab_dark_purple_vs_dark_navy_and_all_colors() -> None:
    """Dark purple Lab/sRGB shades classify as 'purple' while preserving true dark navy/blue and all other colors."""
    from evidencescene.volumetric.graph_types import dominant_color_from_lab

    def _rgb_to_lab_u8(rgb: tuple[int, int, int]) -> list[float]:
        return cv2.cvtColor(np.array([[rgb]], dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(float).tolist()

    # Positive controls: low-L* purple OpenCV Lab samples & dark/mid/bright purple sRGB
    for lab_sample in (
        [36.469, 150.223, 98.938],
        [28.930, 146.508, 101.879],
        [32.730, 147.980, 93.562],
    ):
        assert dominant_color_from_lab(lab_sample) == "purple"
    for rgb in ((70, 25, 95), (55, 20, 85), (65, 30, 75), (85, 35, 95), (125, 70, 170), (140, 50, 190)):
        assert dominant_color_from_lab(_rgb_to_lab_u8(rgb)) == "purple"

    # Negative controls: true dark navy / deep navy / slate / cobalt / royal / sky blue stay 'blue'
    for rgb in ((25, 45, 130), (15, 30, 90), (0, 30, 100), (20, 60, 170), (35, 55, 125), (40, 85, 220), (70, 130, 220)):
        assert dominant_color_from_lab(_rgb_to_lab_u8(rgb)) == "blue"

    # All other canonical & dark colors preserved
    canonical = (
        ((220, 40, 40), "red"),
        ((130, 20, 20), "red"),
        ((110, 20, 30), "red"),
        ((235, 130, 30), "orange"),
        ((235, 220, 40), "yellow"),
        ((40, 175, 55), "green"),
        ((25, 95, 35), "green"),
        ((40, 195, 210), "cyan"),
        ((240, 145, 180), "pink"),
        ((210, 110, 150), "pink"),
        ((130, 75, 40), "brown"),
        ((80, 45, 25), "brown"),
        ((242, 242, 242), "white"),
        ((130, 130, 130), "gray"),
        ((18, 18, 18), "black"),
    )
    for rgb, expected in canonical:
        assert dominant_color_from_lab(_rgb_to_lab_u8(rgb)) == expected

    assert dominant_color_from_lab(None) == "unknown"
    assert dominant_color_from_lab([0.0, 128.0, 128.0]) == "unknown"


def test_overlapping_concept_co_located_alias_preserves_verified_visibility_and_negative_controls() -> None:
    """Re-prompting the exact same static 3D object under a broader overlapping concept preserves
    verified visibility, lifecycle consistency, bidirectional alias linkage, and affordance queries,
    while genuine occlusion, eviction, OOF, color swaps, and geometry swaps still fail closed."""
    blue_box = {"name": "vessel", "center": (0.0, 0.0, 0.04), "extents": (0.11, 0.11, 0.08), "color": (35, 85, 215)}
    cam_pos = (0.0, -0.34, 0.60)
    cam_tgt = (0.0, 0.0, 0.04)

    f1, m1 = _render_scene_boxes_rgbd(
        "c0", cam_pos, cam_tgt, boxes=[blue_box], observation_id="ov_c1", observation_ns=1_000_000_000
    )
    f2, m2 = _render_scene_boxes_rgbd(
        "c0", cam_pos, cam_tgt, boxes=[blue_box], observation_id="ov_c2", observation_ns=1_100_000_000
    )

    service = SceneService()
    client = SceneClient.in_process(service)
    try:
        sc = client.open_scene("co_located_alias_pos")
        r1 = sc.writer.ingest_frames(
            [f1],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_000_000_000, stride=1, enable_tracking=True),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(
                    "c0",
                    mask_bool_hw=m1["vessel"],
                    entity_id_hint="blue_vessel",
                    concept_label="blue vessel",
                    observed_instance_mask=True,
                ),
            ],
        )
        assert r1.entity_states_3d["blue_vessel"]["visibility"] == "verified"

        # Frame 2: same static scene, overlapping concept emits only "vessel" (simulating cross-concept NMS)
        r2 = sc.writer.ingest_frames(
            [f2],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_100_000_000, stride=1, enable_tracking=True),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(
                    "c0",
                    mask_bool_hw=m2["vessel"],
                    entity_id_hint="vessel",
                    concept_label="vessel",
                    observed_instance_mask=True,
                ),
            ],
        )
        ents2 = sc.queries.entities()
        assert ents2.ambiguous_entity_ids == ()
        bv = ents2.entity_states_3d["blue_vessel"]
        vv = ents2.entity_states_3d["vessel"]
        assert bv["visibility"] == "verified"
        assert vv["visibility"] == "verified"
        assert ents2.entity_lifecycles["blue_vessel"]["state"] == "in_fov_verified"
        assert bv["metrics"]["superseded_by_entity_id"] == "vessel"
        assert "vessel" in bv["metrics"]["co_located_entity_ids"]
        assert "vessel" in bv["metrics"]["physical_continuity_peers"]
        assert "blue_vessel" in vv["metrics"]["co_located_entity_ids"]
        assert "blue_vessel" in vv["metrics"]["physical_continuity_peers"]

        # Scene delta sees blue_vessel as stationary (NOT demoted to unknown)
        chg = sc.queries.changes(r1.cursor, r2.cursor)
        assert chg.entity_deltas["blue_vessel"]["delta_class"] == "stationary"

        # Affordance query on the prior concept ID succeeds (never fails with entity_unknown_requires_reobservation)
        aff = sc.queries.propose_contacts("blue_vessel")
        assert aff.reason != "entity_unknown_requires_reobservation"
        assert aff.status in ("ok", "clear", "verified", "proposed") or len(aff.candidates) > 0

        # Negative control A: genuine foreground occlusion -> transitions honestly to occluded & refuses contacts
        blocker = {"name": "blocker", "center": (0.0, -0.17, 0.28), "extents": (0.36, 0.04, 0.36), "color": (120, 120, 125)}
        f3_occ, _ = _render_scene_boxes_rgbd(
            "c0", cam_pos, cam_tgt, boxes=[blue_box, blocker], observation_id="ov_c3_occ", observation_ns=1_200_000_000
        )
        sc.writer.ingest_frames(
            [f3_occ],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_200_000_000, stride=1, enable_tracking=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        bv_occ = sc.queries.entities().entity_states_3d["blue_vessel"]
        assert bv_occ["visibility"] == "occluded"
        assert "superseded_by_entity_id" not in bv_occ["metrics"]
        aff_occ = sc.queries.propose_contacts("blue_vessel")
        assert aff_occ.status == "unknown"
        assert aff_occ.reason == "entity_occluded_requires_reobservation"

        # Negative control E: camera pans away -> out_of_fov
        f4_oof, _ = _render_scene_boxes_rgbd(
            "c0", (2.0, 2.0, 0.8), (3.0, 3.0, 0.0), boxes=[blue_box], observation_id="ov_c4_oof", observation_ns=1_300_000_000
        )
        sc.writer.ingest_frames(
            [f4_oof],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_300_000_000, stride=1, enable_tracking=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        assert sc.queries.entities().entity_states_3d["blue_vessel"]["visibility"] == "out_of_fov"

        # Negative control B: genuine removal -> observed_free evicts both IDs cleanly
        sc_ev = client.open_scene("co_located_alias_evict")
        sc_ev.writer.ingest_frames(
            [f1],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_000_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m1["vessel"], entity_id_hint="blue_vessel", concept_label="blue vessel", observed_instance_mask=True),
            ],
        )
        sc_ev.writer.ingest_frames(
            [f2],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_100_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m2["vessel"], entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True),
            ],
        )
        f_empty, _ = _render_scene_boxes_rgbd(
            "c0", cam_pos, cam_tgt, boxes=[], observation_id="ov_empty", observation_ns=1_200_000_000
        )
        sc_ev.writer.ingest_frames(
            [f_empty],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_200_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ents_ev = sc_ev.queries.entities().entity_states_3d
        assert "blue_vessel" not in ents_ev
        assert "vessel" not in ents_ev

        # Negative control C: different-color object swapped into exact same OBB -> rejected (`appearance_mismatch`)
        red_box = {**blue_box, "color": (215, 35, 35)}
        f_red, m_red = _render_scene_boxes_rgbd(
            "c0", cam_pos, cam_tgt, boxes=[red_box], observation_id="ov_red", observation_ns=1_100_000_000
        )
        sc_swap = client.open_scene("co_located_alias_color_swap")
        sc_swap.writer.ingest_frames(
            [f1],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_000_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m1["vessel"], entity_id_hint="blue_vessel", concept_label="blue vessel", observed_instance_mask=True),
            ],
        )
        sc_swap.writer.ingest_frames(
            [f_red],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_100_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m_red["vessel"], entity_id_hint="red_vessel", concept_label="red vessel", observed_instance_mask=True),
            ],
        )
        bv_swap = sc_swap.queries.entities().entity_states_3d["blue_vessel"]
        assert bv_swap["visibility"] == "unknown"
        assert "superseded_by_entity_id" not in bv_swap["metrics"]
        assert bv_swap["metrics"].get("co_located_rejected_reason") == "appearance_mismatch"
        assert sc_swap.queries.propose_contacts("blue_vessel").reason == "entity_unknown_requires_reobservation"

        # Negative control D: same-color different-geometry object (flat tile -> tall block) -> rejected
        flat_blue = {"name": "vessel", "center": (0.0, 0.0, 0.01), "extents": (0.11, 0.11, 0.02), "color": (35, 85, 215)}
        tall_blue = {"name": "vessel", "center": (0.0, 0.0, 0.06), "extents": (0.11, 0.11, 0.12), "color": (35, 85, 215)}
        f_flat, m_flat = _render_scene_boxes_rgbd(
            "c0", cam_pos, cam_tgt, boxes=[flat_blue], observation_id="ov_flat", observation_ns=1_000_000_000
        )
        f_tall, m_tall = _render_scene_boxes_rgbd(
            "c0", cam_pos, cam_tgt, boxes=[tall_blue], observation_id="ov_tall", observation_ns=1_100_000_000
        )
        sc_geom = client.open_scene("co_located_alias_geom_swap")
        sc_geom.writer.ingest_frames(
            [f_flat],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_000_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m_flat["vessel"], entity_id_hint="blue_tile", concept_label="blue tile", observed_instance_mask=True),
            ],
        )
        sc_geom.writer.ingest_frames(
            [f_tall],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_100_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m_tall["vessel"], entity_id_hint="blue_block", concept_label="blue block", observed_instance_mask=True),
            ],
        )
        bt_swap = sc_geom.queries.entities().entity_states_3d["blue_tile"]
        assert bt_swap["visibility"] != "verified"
        assert "superseded_by_entity_id" not in bt_swap["metrics"]

        # Negative control F: adjacent same-color object nearby MUST NEVER inherit `superseded_by_entity_id`
        adj_a = {"name": "box_a", "center": (-0.09, 0.0, 0.04), "extents": (0.08, 0.08, 0.08), "color": (35, 85, 215)}
        adj_b = {"name": "box_b", "center": (0.09, 0.0, 0.04), "extents": (0.08, 0.08, 0.08), "color": (35, 85, 215)}
        adj_blk = {"name": "occ_a", "center": (-0.09, -0.15, 0.22), "extents": (0.14, 0.03, 0.30), "color": (120, 120, 125)}
        f_adj1, m_adj1 = _render_scene_boxes_rgbd(
            "c0", cam_pos, cam_tgt, boxes=[adj_a, adj_b], observation_id="adj_1", observation_ns=1_000_000_000
        )
        f_adj2, m_adj2 = _render_scene_boxes_rgbd(
            "c0", cam_pos, cam_tgt, boxes=[adj_a, adj_b, adj_blk], observation_id="adj_2", observation_ns=1_100_000_000
        )
        sc_adj = client.open_scene("co_located_alias_adjacent_neg")
        sc_adj.writer.ingest_frames(
            [f_adj1],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_000_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m_adj1["box_a"], entity_id_hint="box_a", concept_label="box", observed_instance_mask=True),
                EntityMaskHint2D("c0", mask_bool_hw=m_adj1["box_b"], entity_id_hint="box_b", concept_label="box", observed_instance_mask=True),
            ],
        )
        sc_adj.writer.ingest_frames(
            [f_adj2],
            config=IngestConfig(clock_id="sim-clk", observation_ns=1_100_000_000, stride=1, enable_tracking=False),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("c0", mask_bool_hw=m_adj2["box_b"], entity_id_hint="box_b", concept_label="box", observed_instance_mask=True),
            ],
        )
        st_adj_a = sc_adj.queries.entities().entity_states_3d["box_a"]
        assert st_adj_a["visibility"] == "occluded"
        assert "superseded_by_entity_id" not in st_adj_a["metrics"]
    finally:
        client.close()




@pytest.mark.parametrize("empty_update", [False, True])
def test_explicit_history_invalidation_preserves_only_the_old_version(empty_update):
    from evidencescene.volumetric.clearance_field import VolumetricClearanceField

    f1, f2, caps1, caps2 = _make_es_c8c_exposures()
    field = VolumetricClearanceField()
    for frame, caps in ((f1, caps1), (f2, caps2)):
        field.integrate_views(
            [CalibratedViewAdapter.from_calibrated_frame(frame)], stride=1,
            robot_link_capsules_world=caps,
        )
    path = [(-0.07, 0.0, 0.09), (0.07, 0.0, 0.09)]
    tool = Capsule3D((0, 0, 0), (0, 0, 0.025), radius_m=0.014)
    version = field.version
    before = field.check_swept_clearance(path, tool, robot_link_capsules_world=caps2)
    assert before.decision == "clear" and before.metrics["history_free_probes"] > 0
    if empty_update:
        field.integrate_views([], invalidate_free_history=True)
    else:
        field.invalidate_free_history()
    head = field.check_swept_clearance(path, tool, robot_link_capsules_world=caps2)
    assert head.decision == "unknown" and head.metrics["history_free_probes"] == 0
    assert field.version > version
    pinned = field.check_swept_clearance(path, tool, field_version=version, robot_link_capsules_world=caps2)
    assert pinned.decision == "clear" and pinned.metrics["history_free_probes"] > 0
