"""EvidenceScene v4.5.1 test suite (es-cib): open-backdrop far-plane free space & thin-utensil es-2j2 refinement.

Verifies over both ``SceneClient.in_process`` and live ``SceneHTTPServer`` (POSIX SHM & binary wire):
1. Open-backdrop far-plane free-space semantics (``far_plane_is_free_space: bool = False``):
   - Default ``far_plane_is_free_space=False`` remains 100% fail-closed (``unknown``) on raw ``NaN``/``+inf`` pixels.
   - Opt-in ``far_plane_is_free_space=True`` (per-frame or batch ``ingest_frames`` override) classifies rays
     landing on raw ``NaN``/``+inf`` far-plane pixels (when verified finite workspace foreground depth exists)
     as ``observed_free_far_plane`` with ``fabricated_depth=False`` across ``assess_approach_clearance``,
     ``VolumetricClearanceField.check_swept_clearance``, two-finger ``evaluate_grasp_proposals_clearance``,
     and ``entity_affordances``.
   - Real finite foreground obstacles intersecting the corridor or silhouette edge still strictly return ``blocked``.
   - Negative fail-closed controls even with ``far_plane_is_free_space=True``:
     * ``0.0`` depth dropout pixels stay ``unknown``;
     * ``exclude_mask=True`` pixels stay ``unknown``;
     * all-``NaN`` dead/dropped depth frames (no finite foreground) stay ``unknown`` and carve zero voxels.
2. Thin-utensil ``es-2j2`` reach-aware grasp refinement:
   - Stage A (``vertical_proximal``): 1.13 cm thin utensil centered at ``r = 0.455 m`` whose proximal handle
     extends just inside ``r_vertical_max_m = 0.450 m`` returns ``ready`` with ``reach_mode="vertical_proximal"``.
   - Stage B (``tilted_approach``): 1.13 cm tangential thin utensil at ``r = 0.469 m`` under ``r_vertical_max_m = 0.450 m``
     succeeds via oblique jaw angles + object-fitted pre-close jaw span with ``support_clearance_m >= 0.0015 m``.
   - Physically table-colliding far overshoot still returns honest ``decision="unreachable"``.
3. Full HTTP POSIX SHM (``use_shm=True``) and binary wire (``use_shm=False``) parity.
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


def _render_open_backdrop_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    table_xy: tuple[float, float, float, float] | None = (0.04, 0.36, -0.16, 0.16),
    plane_z: float = 0.0,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 250.0,
    fy: float = 250.0,
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    backdrop_value: float = float("nan"),
    posinf_top_rows: int = 0,
    far_plane_is_free_space: bool = False,
    exclude_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    """Analytical pinhole raytracer with finite tabletop island surrounded by open sky (NaN / +inf / 0.0)."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    t_best = np.full(len(dirs_w), np.inf, dtype=np.float64)
    rgb = np.full((len(dirs_w), 3), (32, 36, 44), dtype=np.uint8)

    if table_xy is not None:
        tx0, tx1, ty0, ty1 = table_xy
        dz = dirs_w[:, 2]
        t_pl = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
        hx = ori[0] + t_pl * dirs_w[:, 0]
        hy = ori[1] + t_pl * dirs_w[:, 1]
        in_table = (t_pl >= min_depth_m) & (t_pl <= max_depth_m) & (hx >= tx0) & (hx <= tx1) & (hy >= ty0) & (hy <= ty1)
        t_best = np.where(in_table, t_pl, t_best)
        rgb[in_table] = (182, 184, 188)

    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best) & (tmin <= max_depth_m)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    hit_finite = np.isfinite(t_best) & (t_best <= max_depth_m)
    depth_m = np.where(hit_finite, t_best, backdrop_value).reshape(height, width).astype(np.float32)
    if posinf_top_rows > 0:
        sky_top = ~hit_finite.reshape(height, width)
        sky_top[posinf_top_rows:, :] = False
        depth_m[sky_top] = np.float32(np.inf)

    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        mount="head",
        valid_mask=valid_mask,
        exclude_mask=exclude_mask,
        observation_ns=observation_ns,
        far_plane_is_free_space=far_plane_is_free_space,
    )


def _render_tabletop_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 280,
    height: int = 220,
    fx: float = 340.0,
    fy: float = 340.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    return _render_open_backdrop_scene(
        camera_id,
        cam_pos=cam_pos,
        target=target,
        table_xy=(-2.0, 2.0, -2.0, 2.0),
        plane_z=plane_z,
        boxes=boxes,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        backdrop_value=0.0,
        observation_ns=observation_ns,
    )


def _make_pose_at(xyz: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def test_v451_open_backdrop_far_plane_free_space_semantics() -> None:
    """es-cib AC #1: default fail-closed vs opt-in open-backdrop far-plane free space + obstacle priority."""
    # Small floating tabletop around x=[0.08, 0.34], y=[-0.12, 0.12] seen from a low oblique head camera:
    # the air above the cube (z=0.10..0.32) projects directly onto raw NaN/+inf open sky (>60% of frame).
    cube = ((0.18, 0.23, -0.025, 0.025, 0.0, 0.055), (220, 60, 48))
    cam_pos = (-0.28, -0.22, 0.22)
    target = (0.20, 0.0, 0.06)
    table_xy = (0.08, 0.34, -0.12, 0.12)

    f_default = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=False,
        observation_ns=1_000_000,
    )
    # Confirm significant NaN/+inf backdrop AND finite foreground exist
    nan_or_inf_ratio = float(np.mean(np.isnan(f_default.depth_m) | np.isposinf(f_default.depth_m)))
    assert nan_or_inf_ratio >= 0.55, f"Expected open backdrop with >=55% NaN/+inf, got {nan_or_inf_ratio:.2f}"
    assert int(np.count_nonzero(np.isfinite(f_default.depth_m))) >= 1000

    f_optin = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=True,
        observation_ns=2_000_000,
    )
    # Same open-backdrop scene WITH a real foreground obstacle directly across the approach/swept corridor!
    blocker = ((0.185, 0.225, -0.04, 0.04, 0.14, 0.17), (55, 130, 215))
    f_blocked = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube, blocker],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=True,
        observation_ns=3_000_000,
    )

    # Overhead corridor from z=0.28 down to z=0.10 directly above cube (projects onto open sky!)
    corr_start = (0.205, 0.0, 0.20)
    corr_end = (0.205, 0.0, 0.10)
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.015)

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Default far_plane_is_free_space=False -> strictly fail-closed (`unknown`)!
        sc_def = client.open_scene("v451_fp_default")
        sc_def.writer.ingest_frames([f_default], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)

        app_def = sc_def.queries.approach_clearance(corr_start, corr_end, corridor_radius_m=0.018)
        assert app_def["decision"] == "unknown", app_def
        assert app_def["metrics"]["far_plane_free_space_used"] is False
        assert app_def["metrics"]["fabricated_depth"] is False

        sw_def = sc_def.queries.swept_clearance(
            [_make_pose_at(corr_start), _make_pose_at(corr_end)],
            tool_cap,
            unknown_policy="conservative",
        )
        assert sw_def["decision"] == "unknown", sw_def
        assert sw_def["metrics"]["far_plane_free_space_used"] is False
        assert sw_def["metrics"]["observed_free_far_plane_probes"] == 0
        assert sw_def["metrics"]["fabricated_depth"] is False

        aff_def = sc_def.queries.entity_affordances(
            "cube",
            seed_world_xyz_m=(0.205, 0.0, 0.045),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.08,
            approach_height_m=0.15,
            check_neighbor_clearance=True,
        )
        assert aff_def["decision"] != "ready", f"Default fail-closed must NOT certify open-sky grasp: {aff_def}"

        # (b1) Opt-in via frame flag far_plane_is_free_space=True -> clear & ready!
        sc_opt = client.open_scene("v451_fp_optin_frame")
        sc_opt.writer.ingest_frames([f_optin], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)

        app_opt = sc_opt.queries.approach_clearance(corr_start, corr_end, corridor_radius_m=0.018)
        assert app_opt["decision"] == "clear", app_opt
        assert app_opt["metrics"]["far_plane_free_space_used"] is True
        assert app_opt["metrics"]["observed_free_far_plane_samples"] > 0
        assert app_opt["metrics"]["fabricated_depth"] is False

        sw_opt = sc_opt.queries.swept_clearance(
            [_make_pose_at(corr_start), _make_pose_at(corr_end)],
            tool_cap,
            unknown_policy="conservative",
        )
        assert sw_opt["decision"] == "clear", sw_opt
        assert sw_opt["observed_free_ratio"] >= 0.99
        assert sw_opt["metrics"]["far_plane_free_space_used"] is True
        assert sw_opt["metrics"]["observed_free_far_plane_probes"] > 0
        assert sw_opt["metrics"]["fabricated_depth"] is False

        # Out-of-FOV corridor above the top of the camera frustum MUST stay fail-closed (`unknown`)!
        sw_oof = sc_opt.queries.swept_clearance(
            [_make_pose_at((0.205, 0.0, 0.32)), _make_pose_at((0.205, 0.0, 0.25))],
            tool_cap,
            unknown_policy="conservative",
        )
        assert sw_oof["decision"] == "unknown", sw_oof

        aff_opt = sc_opt.queries.entity_affordances(
            "cube",
            seed_world_xyz_m=(0.205, 0.0, 0.045),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.08,
            approach_height_m=0.15,
            check_neighbor_clearance=True,
        )
        assert aff_opt["decision"] == "ready", aff_opt
        assert len(aff_opt["proposals"]) >= 1
        assert aff_opt["proposals"][0]["neighbor_clearance_decision"] == "clear"
        assert aff_opt["metrics"]["far_plane_free_space_used"] is True
        assert aff_opt["metrics"]["fabricated_depth"] is False

        # (b2) Opt-in via batch override `ingest_frames(..., far_plane_is_free_space=True)` on a default frame!
        sc_batch = client.open_scene("v451_fp_optin_batch")
        sc_batch.writer.ingest_frames(
            [f_default],
            plane_hint=PlaneHint.horizontal(0.0),
            enable_entity_graph=True,
            far_plane_is_free_space=True,
        )
        app_batch = sc_batch.queries.approach_clearance(corr_start, corr_end, corridor_radius_m=0.018)
        assert app_batch["decision"] == "clear", app_batch
        sw_batch = sc_batch.queries.swept_clearance(
            [_make_pose_at(corr_start), _make_pose_at(corr_end)],
            tool_cap,
            unknown_policy="conservative",
        )
        assert sw_batch["decision"] == "clear", sw_batch
        assert sw_batch["metrics"]["far_plane_free_space_used"] is True

        # (b3) Cache invalidation: toggling far_plane_is_free_space False -> True on identical depth buffer updates snapshot!
        sc_def.writer.ingest_frames(
            [f_default],
            clock_id="evidencescene-clock",
            observation_ns=2_500_000,
            plane_hint=PlaneHint.horizontal(0.0),
            enable_entity_graph=True,
            far_plane_is_free_space=True,
        )
        sw_toggled = sc_def.queries.swept_clearance(
            [_make_pose_at(corr_start), _make_pose_at(corr_end)],
            tool_cap,
            unknown_policy="conservative",
        )
        assert sw_toggled["decision"] == "clear", sw_toggled
        assert sw_toggled["metrics"]["far_plane_free_space_used"] is True

        # (c) Real foreground obstacle intersecting corridor STILL returns `blocked` even when far_plane_is_free_space=True!
        sc_blk = client.open_scene("v451_fp_blocked")
        sc_blk.writer.ingest_frames([f_blocked], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)

        app_blk = sc_blk.queries.approach_clearance(corr_start, corr_end, corridor_radius_m=0.018)
        assert app_blk["decision"] == "blocked", app_blk
        assert app_blk["metrics"]["fabricated_depth"] is False

        sw_blk = sc_blk.queries.swept_clearance(
            [_make_pose_at(corr_start), _make_pose_at(corr_end)],
            tool_cap,
            unknown_policy="conservative",
        )
        assert sw_blk["decision"] == "blocked", sw_blk
        assert sw_blk["metrics"]["fabricated_depth"] is False
    finally:
        client.close()


def test_v451_far_plane_fail_closed_controls_dropout_exclude_and_dead_frame() -> None:
    """es-cib safety controls: 0.0 dropout, exclude_mask, and all-NaN dead frames MUST stay fail-closed."""
    cube = ((0.18, 0.23, -0.025, 0.025, 0.0, 0.055), (220, 60, 48))
    cam_pos = (-0.28, -0.22, 0.22)
    target = (0.20, 0.0, 0.06)
    table_xy = (0.08, 0.34, -0.12, 0.12)
    corr_start = (0.205, 0.0, 0.20)
    corr_end = (0.205, 0.0, 0.10)
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.015)

    # Control 1: 0.0 depth dropout pixels (NOT raw NaN/+inf) even with far_plane_is_free_space=True -> MUST stay unknown!
    f_zero_drop = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=0.0,
        far_plane_is_free_space=True,
        observation_ns=1_000_000,
    )

    # Control 2: exclude_mask=True across upper image (robot arm occluding sky) -> MUST stay unknown!
    excl = np.zeros((190, 240), dtype=np.bool_)
    excl[:130, :] = True
    f_excluded = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        exclude_mask=excl,
        far_plane_is_free_space=True,
        observation_ns=2_000_000,
    )

    # Control 3: All-NaN dead/dropped depth frame (0 finite foreground pixels) -> MUST stay unknown!
    f_dead_nan = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=None,
        boxes=[],
        backdrop_value=float("nan"),
        far_plane_is_free_space=True,
        observation_ns=3_000_000,
    )
    assert int(np.count_nonzero(np.isfinite(f_dead_nan.depth_m))) == 0

    client = SceneClient.in_process(SceneService())
    try:
        # 1. 0.0 dropout stays strictly unknown
        sc_z = client.open_scene("v451_ctrl_zero_dropout")
        sc_z.writer.ingest_frames([f_zero_drop], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        assert sc_z.queries.approach_clearance(corr_start, corr_end)["decision"] == "unknown"
        sw_z = sc_z.queries.swept_clearance([_make_pose_at(corr_start), _make_pose_at(corr_end)], tool_cap)
        assert sw_z["decision"] == "unknown", sw_z
        assert sw_z["metrics"]["observed_free_far_plane_probes"] == 0

        # 2. exclude_mask=True stays strictly unknown
        sc_e = client.open_scene("v451_ctrl_exclude_mask")
        sc_e.writer.ingest_frames([f_excluded], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        assert sc_e.queries.approach_clearance(corr_start, corr_end)["decision"] == "unknown"
        sw_e = sc_e.queries.swept_clearance([_make_pose_at(corr_start), _make_pose_at(corr_end)], tool_cap)
        assert sw_e["decision"] == "unknown", sw_e
        assert sw_e["metrics"]["observed_free_far_plane_probes"] == 0

        # 3. All-NaN dead frame stays strictly unknown AND does not carve previously observed obstacles!
        sc_d = client.open_scene("v451_ctrl_dead_nan")
        sc_d.writer.ingest_frames([f_dead_nan], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        assert sc_d.queries.approach_clearance(corr_start, corr_end)["decision"] == "unknown"
        sw_d = sc_d.queries.swept_clearance([_make_pose_at(corr_start), _make_pose_at(corr_end)], tool_cap)
        assert sw_d["decision"] == "unknown", sw_d
        assert sw_d["metrics"]["observed_free_far_plane_probes"] == 0

        # Also verify dead all-NaN frame ingested AFTER a real blocked scene does NOT carve away the real obstacle!
        blocker = ((0.185, 0.225, -0.04, 0.04, 0.14, 0.17), (55, 130, 215))
        f_real_blk = _render_open_backdrop_scene(
            "head",
            cam_pos=cam_pos,
            target=target,
            table_xy=table_xy,
            boxes=[cube, blocker],
            backdrop_value=float("nan"),
            far_plane_is_free_space=True,
            observation_ns=4_000_000,
        )
        f_dead_after = _render_open_backdrop_scene(
            "head_2",
            cam_pos=cam_pos,
            target=target,
            table_xy=None,
            boxes=[],
            backdrop_value=float("nan"),
            far_plane_is_free_space=True,
            observation_ns=5_000_000,
        )
        sc_carve = client.open_scene("v451_ctrl_dead_no_carve")
        sc_carve.writer.ingest_frames([f_real_blk], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc_carve.writer.ingest_frames([f_dead_after], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sw_after_dead = sc_carve.queries.swept_clearance([_make_pose_at(corr_start), _make_pose_at(corr_end)], tool_cap)
        assert sw_after_dead["decision"] == "blocked", sw_after_dead
    finally:
        client.close()


def test_v451_es_2j2_thin_utensil_proximal_and_oblique_tilted_refinement() -> None:
    """es-cib AC #2: Stage A proximal margin & Stage B oblique/fitted tilted grasp on 1.13 cm utensils."""
    # Case 1 (Stage A — vertical_proximal):
    # Thin 1.13 cm radially oriented utensil centered at x=0.455 m (length 16 cm -> extends from x=0.375 to 0.535,
    # wait: test the TIGHT boundary specifically! A 1.13 cm fork centered at r=0.455 m whose proximal end only
    # reaches inward to r=0.445 m — just 5 mm inside r_vertical_max_m=0.450 m!).
    # Wait: width 0.020 m (y=[-0.010, 0.010]), length 0.020 m? No, utensil length ~0.16 m with handle tip at x=0.445:
    # center x=0.525? Better: utensil length 0.14 m angled ~78 deg so center is at r=0.455 m and proximal handle
    # extends inward just to x=0.444 m (6 mm inside r_vmax=0.450 m -> previously missed by 0.004 m + mean pull!).
    # Specifically, place an elongated 12 cm utensil centered at (0.455, 0.0) slightly canted so its proximal end
    # sits at r=0.445 m (only 5 mm inside r_vmax=0.450 m!):
    # Let x span [0.444, 0.466] -> no, x span [0.444, 0.544] has center 0.494; wait: to have center ~0.455 AND
    # proximal tip at ~0.445, that's a 2.0 cm radial extent — which is a thin utensil oriented ~80° off radial,
    # e.g. x in [0.445, 0.465] (center x=0.455), y in [-0.075, 0.075] (length 15 cm, minor width 2.0 cm, h=1.13 cm)!
    # Let's check r at the middle of the proximal edge (x=0.445, y=0.0): r = 0.445 m <= 0.450 m - 0.0015 m = 0.4485 m!
    utensil_stage_a = ((0.445, 0.465, -0.075, 0.075, 0.0, 0.0113), (195, 198, 205))
    f_stage_a = _render_tabletop_scene(
        "overhead",
        cam_pos=(0.35, -0.18, 0.62),
        target=(0.455, 0.0, 0.006),
        boxes=[utensil_stage_a],
        observation_ns=1_000_000,
    )

    # Case 2 (Stage B — tilted_approach on thin 1.13 cm utensil with min_u parallel to radial at r=0.469 m):
    # Centered at (0.469, 0.0), tangential length 16 cm (y in [-0.080, 0.080]), minor width 1.6 cm (x in [0.461, 0.477]),
    # height 1.13 cm -> ALL pixels have r >= 0.461 m > r_vertical_max_m = 0.450 m, AND min_u = (1, 0) is strictly radial!
    utensil_stage_b = ((0.461, 0.477, -0.080, 0.080, 0.0, 0.0113), (195, 198, 205))
    f_stage_b = _render_tabletop_scene(
        "overhead",
        cam_pos=(0.36, -0.18, 0.62),
        target=(0.469, 0.0, 0.006),
        boxes=[utensil_stage_b],
        observation_ns=2_000_000,
    )

    # Case 3 (Honest fail-closed unreachable via table-collision gate):
    # Same thin 1.13 cm tangential utensil at r=0.500 m under r_vertical_max_m=0.450 m
    # (5.0 cm overshoot -> theta ~= 25.3 deg is within max_tilt=0.45 rad, YET physically collides with table!)
    utensil_far = ((0.492, 0.508, -0.080, 0.080, 0.0, 0.0113), (195, 198, 205))
    f_far = _render_tabletop_scene(
        "overhead",
        cam_pos=(0.39, -0.18, 0.62),
        target=(0.500, 0.0, 0.006),
        boxes=[utensil_far],
        observation_ns=3_000_000,
    )

    reach_kwargs = dict(
        support_plane_z_m=0.0,
        max_jaw_width_m=0.074,
        open_jaw_span_m=0.074,
        finger_thickness_m=0.014,
        finger_pad_length_m=0.035,
        wrist_to_tcp_m=0.125,
        base_xy_m=(0.0, 0.0),
        r_vertical_max_m=0.450,
        max_approach_tilt_rad=0.45,
        check_neighbor_clearance=True,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # Stage A: vertical_proximal succeeds inside r_vertical_max_m=0.450 m
        sc_a = client.open_scene("v451_utensil_stage_a")
        sc_a.writer.ingest_frames([f_stage_a], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_a = sc_a.queries.entity_affordances(
            "utensil_a",
            seed_world_xyz_m=(0.455, 0.0, 0.006),
            **reach_kwargs,
        )
        assert aff_a["decision"] == "ready", aff_a
        top_a = aff_a["proposals"][0]
        assert top_a["reach_mode"] == "vertical_proximal", top_a
        gx_a, gy_a, gz_a = top_a["grasp_xyz_m"]
        assert math.hypot(gx_a, gy_a) <= 0.450 + 1e-4, f"Proximal grasp must lie within r_vmax: {top_a['grasp_xyz_m']}"
        assert float(top_a["support_clearance_m"]) >= 0.0015, top_a
        assert gz_a > 0.0015

        # Stage B: tilted_approach succeeds on thin 1.13 cm tangential utensil at r=0.469 m via oblique/fitted jaw
        sc_b = client.open_scene("v451_utensil_stage_b")
        sc_b.writer.ingest_frames([f_stage_b], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_b = sc_b.queries.entity_affordances(
            "utensil_b",
            seed_world_xyz_m=(0.469, 0.0, 0.006),
            **reach_kwargs,
        )
        assert aff_b["decision"] == "ready", aff_b
        top_b = aff_b["proposals"][0]
        assert top_b["reach_mode"] == "tilted_approach", top_b
        assert float(top_b["support_clearance_m"]) >= 0.0015, top_b
        assert float(top_b["required_jaw_width_m"]) <= 0.074 + 1e-6
        pose_b = np.asarray(top_b["grasp_pose_4x4"], dtype=np.float64)
        assert pose_b.shape == (4, 4)
        assert abs(float(np.linalg.det(pose_b[:3, :3])) - 1.0) < 1e-4
        # Approach axis must tilt outward so wrist pulls inward within r_vertical_max_m
        ax_b = np.asarray(top_b["approach_axis_xyz"], dtype=np.float64)
        assert ax_b[0] > 0.05 and ax_b[2] < -0.5

        # Stage C: physically impossible overshoot stays honest unreachable
        sc_far = client.open_scene("v451_utensil_far")
        sc_far.writer.ingest_frames([f_far], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        aff_far = sc_far.queries.entity_affordances(
            "utensil_far",
            seed_world_xyz_m=(0.500, 0.0, 0.006),
            **reach_kwargs,
        )
        assert aff_far["decision"] == "unreachable", aff_far
        assert aff_far["proposals"] == []
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [False, True])
def test_v451_http_shm_and_binary_wire_parity(use_shm: bool) -> None:
    """es-cib AC #3: Live SceneHTTPServer POSIX SHM and binary framing preserve far_plane_is_free_space identically."""
    cube = ((0.18, 0.23, -0.025, 0.025, 0.0, 0.055), (220, 60, 48))
    cam_pos = (-0.28, -0.22, 0.22)
    target = (0.20, 0.0, 0.06)
    table_xy = (0.08, 0.34, -0.12, 0.12)
    corr_start = (0.205, 0.0, 0.20)
    corr_end = (0.205, 0.0, 0.10)
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.015)

    f_default = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=False,
        observation_ns=1_000_000,
    )
    f_optin = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=True,
        observation_ns=2_000_000,
    )

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            # 1. Default fail-closed over wire
            sc_def = client.open_scene(f"v451_wire_def_{int(use_shm)}")
            sc_def.writer.ingest_frames([f_default], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            assert sc_def.queries.approach_clearance(corr_start, corr_end)["decision"] == "unknown"
            assert sc_def.queries.swept_clearance([_make_pose_at(corr_start), _make_pose_at(corr_end)], tool_cap)["decision"] == "unknown"

            # 2. Per-frame far_plane_is_free_space=True survives WireFrame (SHM + binary)
            sc_opt = client.open_scene(f"v451_wire_opt_{int(use_shm)}")
            sc_opt.writer.ingest_frames([f_optin], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            app_res = sc_opt.queries.approach_clearance(corr_start, corr_end)
            assert app_res["decision"] == "clear", app_res
            assert app_res["metrics"]["far_plane_free_space_used"] is True
            assert app_res["metrics"]["fabricated_depth"] is False

            sw_res = sc_opt.queries.swept_clearance([_make_pose_at(corr_start), _make_pose_at(corr_end)], tool_cap)
            assert sw_res["decision"] == "clear", sw_res
            assert sw_res["metrics"]["far_plane_free_space_used"] is True
            assert sw_res["metrics"]["observed_free_far_plane_probes"] > 0
            assert sw_res["metrics"]["fabricated_depth"] is False

            aff_res = sc_opt.queries.entity_affordances(
                "cube",
                seed_world_xyz_m=(0.205, 0.0, 0.045),
                support_plane_z_m=0.0,
                max_jaw_width_m=0.08,
                approach_height_m=0.15,
                check_neighbor_clearance=True,
            )
            assert aff_res["decision"] == "ready", aff_res
            assert aff_res["metrics"]["far_plane_free_space_used"] is True
            assert aff_res["metrics"]["fabricated_depth"] is False

            # 3. Batch override `ingest_frames(..., far_plane_is_free_space=True)` over wire
            sc_b = client.open_scene(f"v451_wire_batch_{int(use_shm)}")
            sc_b.writer.ingest_frames(
                [f_default],
                plane_hint=PlaneHint.horizontal(0.0),
                enable_entity_graph=True,
                far_plane_is_free_space=True,
            )
            assert sc_b.queries.approach_clearance(corr_start, corr_end)["decision"] == "clear"
            assert sc_b.queries.swept_clearance([_make_pose_at(corr_start), _make_pose_at(corr_end)], tool_cap)["decision"] == "clear"
        finally:
            client.close()
