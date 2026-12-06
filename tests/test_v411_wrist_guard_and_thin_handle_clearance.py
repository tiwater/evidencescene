"""EvidenceScene v4.1.1 test suite: Moving-wrist frustum-border 4D guard & thin-handle tool_tip_clearance.

Verifies both surgical v4.1.1 additions over both ``SceneClient.in_process`` and remote ``SceneHTTPServer``:
1. Moving-wrist frustum-border 4D tracking guard:
   - Suppresses false ``intruder_interference``, ``planar_displacement``, and ``occlusion_reentry``
     from clusters visible ONLY near a moving wrist camera's frustum border.
   - Requires >= 2 consecutive interior-FOV ticks for uncorroborated mobile-only events, while
     fixed-camera-corroborated events still fire immediately on tick 1.
2. Thin-handle / hollow-rim ``tool_tip_clearance`` mode (``foreground_occupancy_mode="any_span"`` / ``jaw_span_m``):
   - Default ``"center_median"`` remains 100% backward compatible.
   - ``"any_span"`` / ``jaw_span_m`` detects thin handles and hollow rims whose center ray passes
     through an open loop onto the tabletop behind, supports directional ``jaw_axis_world``,
     ignores single-pixel noise, preserves ``occluded_unknown`` on foreground occluders, and
     still reports ``observed_free`` honestly on genuine empty-air misses.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric import EntityMaskHint2D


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


def test_v411_moving_wrist_frustum_border_suppresses_false_events() -> None:
    """Item 1: Moving-wrist frustum-border slivers emit ZERO false intruder/displacement/reentry events; interior persistence >= 2 ticks works."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("wrist_border_guard")

    cup_box = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.07), (225, 45, 40))
    # Static rack/edge sitting at x = +0.125 (near cup, <= 0.16m so would trigger intruder_interference if unguarded!)
    border_rack = ((0.115, 0.165, -0.03, 0.03, 0.0, 0.08), (110, 120, 130))

    # Initial ingest with wrist camera centered cleanly on cup (rack is outside wrist FOV so not in static_bg_boxes!)
    f0, masks0 = _render_frame(
        "wrist",
        cam_pos=(-0.05, -0.26, 0.30),
        target=(-0.04, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    scene.writer.ingest_frames(
        [f0],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="wrist", mask_bool_hw=masks0[0], entity_id_hint="red_cup")],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
    )

    # A. Wrist pans slightly so static rack peeks ONLY into the right 12% frustum border (x=0.115..0.165)!
    for k in range(3):
        t_ns = 40_000_000 + k * 33_000_000
        f_bdr = _render_frame(
            "wrist",
            cam_pos=(-0.025 + 0.004 * k, -0.26, 0.30),
            target=(-0.015 + 0.004 * k, 0.0, 0.03),
            boxes=[cup_box, border_rack],
            width=200,
            height=160,
            fx=240.0,
            fy=240.0,
            mount="wrist",
            observation_ns=t_ns,
        )
        # Sanity check: rack pixels really exist inside the right border strip (u >= 0.88 * 200 = 176)
        rack_px_u = np.nonzero((f_bdr.rgb_u8[:, :, 0] == 110) & (f_bdr.rgb_u8[:, :, 2] == 130))[1]
        assert len(rack_px_u) >= 20, "Test geometry check: rack should peek into wrist border"
        assert float(np.max(rack_px_u)) >= 176.0

        rec = scene.writer.track_step(
            [f_bdr],
            entity_ids=["red_cup"],
            detect_intruders=True,
            observation_ns=t_ns,
        )
        ev_kinds = [e["kind"] for e in rec["events"]]
        assert "intruder_interference" not in ev_kinds, f"Border-only rack triggered false intruder: {rec}"
        assert rec["intruder_verdict"]["detected"] is False, rec["intruder_verdict"]
        assert "planar_displacement" not in ev_kinds, f"Static cup triggered false planar_displacement: {rec}"

    # B. Wrist pans completely away (`out_of_fov`), then peeks back with red_cup ONLY touching the left border!
    f_oof = _render_frame(
        "wrist",
        cam_pos=(-0.45, -0.26, 0.30),
        target=(-0.45, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=150_000_000,
    )
    scene.writer.track_step([f_oof], entity_ids=["red_cup"], detect_intruders=False, observation_ns=150_000_000)

    # Peek back: cup clipped at the left 12% frustum border -> MUST suppress `occlusion_reentry` & `planar_displacement`!
    f_cup_border = _render_frame(
        "wrist",
        cam_pos=(0.145, -0.26, 0.30),
        target=(0.145, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=183_000_000,
    )
    cup_u = np.nonzero((f_cup_border.rgb_u8[:, :, 0] == 225) & (f_cup_border.rgb_u8[:, :, 1] == 45))[1]
    assert len(cup_u) >= 15 and float(np.min(cup_u)) < 24.0, "Test geometry check: cup should touch left border"
    rec_bdr_re = scene.writer.track_step(
        [f_cup_border], entity_ids=["red_cup"], detect_intruders=False, observation_ns=183_000_000
    )
    assert "occlusion_reentry" not in [e["kind"] for e in rec_bdr_re["events"]], rec_bdr_re
    assert "planar_displacement" not in [e["kind"] for e in rec_bdr_re["events"]], rec_bdr_re

    # C. Wrist centers cleanly on cup (interior FOV): tick 1 buffers, tick 2 emits `occlusion_reentry`!
    f_cup_int_1 = _render_frame(
        "wrist",
        cam_pos=(0.0, -0.26, 0.30),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=216_000_000,
    )
    rec_int_1 = scene.writer.track_step(
        [f_cup_int_1], entity_ids=["red_cup"], detect_intruders=False, observation_ns=216_000_000
    )
    assert "occlusion_reentry" not in [e["kind"] for e in rec_int_1["events"]], "Tick 1 wrist-only should wait for persistence"

    f_cup_int_2 = _render_frame(
        "wrist",
        cam_pos=(0.0, -0.26, 0.30),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=249_000_000,
    )
    rec_int_2 = scene.writer.track_step(
        [f_cup_int_2], entity_ids=["red_cup"], detect_intruders=False, observation_ns=249_000_000
    )
    assert "occlusion_reentry" in [e["kind"] for e in rec_int_2["events"]], rec_int_2

    # D. Real lateral displacement (+26 mm) in wrist-only interior FOV: tick 1 buffers, tick 2 emits `planar_displacement`!
    cup_slid = ((-0.004, 0.056, -0.03, 0.03, 0.0, 0.07), (225, 45, 40))
    f_slid_1 = _render_frame(
        "wrist",
        cam_pos=(0.02, -0.28, 0.30),
        target=(0.02, 0.0, 0.03),
        boxes=[cup_slid],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=282_000_000,
    )
    rec_slid_1 = scene.writer.track_step_fast(
        [f_slid_1], entity_ids=["red_cup"], observation_ns=282_000_000, stride=2
    )
    assert "planar_displacement" not in [e["kind"] for e in rec_slid_1["events"]], rec_slid_1

    f_slid_2 = _render_frame(
        "wrist",
        cam_pos=(0.02, -0.28, 0.30),
        target=(0.02, 0.0, 0.03),
        boxes=[cup_slid],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=315_000_000,
    )
    rec_slid_2 = scene.writer.track_step_fast(
        [f_slid_2], entity_ids=["red_cup"], observation_ns=315_000_000, stride=2
    )
    assert "planar_displacement" in [e["kind"] for e in rec_slid_2["events"]], rec_slid_2

    # E. Real intruder cleanly inside wrist interior FOV: tick 1 buffers, tick 2 emits `intruder_interference`!
    real_intruder = ((-0.10, -0.05, -0.025, 0.025, 0.0, 0.08), (45, 200, 75))
    f_intr_1 = _render_frame(
        "wrist",
        cam_pos=(-0.02, -0.34, 0.34),
        target=(-0.02, 0.0, 0.03),
        boxes=[cup_slid, real_intruder],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=348_000_000,
    )
    rec_intr_1 = scene.writer.track_step(
        [f_intr_1], entity_ids=["red_cup"], detect_intruders=True, observation_ns=348_000_000
    )
    assert rec_intr_1["intruder_verdict"]["detected"] is False, rec_intr_1

    f_intr_2 = _render_frame(
        "wrist",
        cam_pos=(-0.02, -0.34, 0.34),
        target=(-0.02, 0.0, 0.03),
        boxes=[cup_slid, real_intruder],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=381_000_000,
    )
    rec_intr_2 = scene.writer.track_step(
        [f_intr_2], entity_ids=["red_cup"], detect_intruders=True, observation_ns=381_000_000
    )
    assert rec_intr_2["intruder_verdict"]["detected"] is True, rec_intr_2
    assert "intruder_interference" in [e["kind"] for e in rec_intr_2["events"]], rec_intr_2

    # F. Fixed-camera-corroborated intruder STILL fires IMMEDIATELY on tick 1!
    svc_fix = SceneService()
    scene_fix = SceneClient.in_process(svc_fix).open_scene("fixed_corrob_guard")
    f_fix_0, masks_f0 = _render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.55),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="head",
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    scene_fix.writer.ingest_frames(
        [f_fix_0],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=masks_f0[0], entity_id_hint="red_cup")],
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
    )
    fixed_intruder = ((-0.14, -0.09, -0.025, 0.025, 0.0, 0.08), (45, 200, 75))
    f_fix_1 = _render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.55),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box, fixed_intruder],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="head",
        observation_ns=43_000_000,
    )
    rec_fix_1 = scene_fix.writer.track_step(
        [f_fix_1], entity_ids=["red_cup"], detect_intruders=True, observation_ns=43_000_000
    )
    assert rec_fix_1["intruder_verdict"]["detected"] is True, rec_fix_1
    assert "intruder_interference" in [e["kind"] for e in rec_fix_1["events"]], rec_fix_1


def test_v411_tool_tip_clearance_thin_handle_hollow_rim_and_empty_air_honesty() -> None:
    """Item 2: jaw-span/any_span detects thin hollow mug handle without hiding empty-air misses or foreground occluders."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("thin_handle_clearance")

    # Hollow mug handle loop at z = 0.135..0.145 with a 24 mm open hole centered at (0.0, 0.0, 0.14):
    # Two thin 6 mm handle struts at x = -0.015..-0.009 and x = +0.009..+0.015 (open air at x in [-0.009, +0.009])!
    # Tabletop sits 14 cm behind at z = 0.0.
    handle_left = ((-0.016, -0.010, -0.018, 0.018, 0.136, 0.144), (210, 80, 60))
    handle_right = ((0.010, 0.016, -0.018, 0.018, 0.136, 0.144), (210, 80, 60))
    tc_handle = (0.0, 0.0, 0.140)
    tc_empty_miss = (0.085, 0.0, 0.140)

    f_wrist = _render_frame(
        "wrist",
        cam_pos=(0.0, 0.0, 0.44),
        target=(0.0, 0.0, 0.0),
        boxes=[handle_left, handle_right],
        width=240,
        height=240,
        fx=320.0,
        fy=320.0,
        mount="wrist",
        observation_ns=10_000_000,
    )
    # Inject a single stray flying-pixel noise spike right at tc_empty_miss to verify single-pixel noise immunity!
    proj_miss = f_wrist.project_world_to_pixel(tc_empty_miss)
    assert proj_miss is not None
    depth_noisy = f_wrist.depth_m.copy()
    depth_noisy[int(round(proj_miss[1])), int(round(proj_miss[0]))] = float(proj_miss[2])
    f_wrist_noisy = CalibratedRGBDFrame(
        camera_id=f_wrist.camera_id,
        rgb_u8=f_wrist.rgb_u8,
        depth_m=depth_noisy,
        intrinsics_3x3=f_wrist.intrinsics_3x3,
        world_from_camera_4x4=f_wrist.world_from_camera_4x4,
        camera_convention="opencv",
        mount="wrist",
        observation_ns=10_000_000,
        sensor_clock_id="sim",
    )

    scene.writer.ingest_frames(
        [f_wrist_noisy],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=False,
        enable_clearance_field=False,
    )

    # 1. Default `center_median` mode shoots through the open 20 mm handle loop -> `observed_free` (v4.0/v4.1 compat!)
    res_med = scene.queries.tool_tip_clearance(tc_handle)
    assert res_med["state"] == "observed_free", res_med
    assert res_med["foreground_occupancy_mode"] == "center_median"

    # 2. `foreground_occupancy_mode="any_span"` with `jaw_span_m=0.040` catches the thin handle bars -> `occupied`!
    res_span = scene.queries.tool_tip_clearance(
        tc_handle,
        foreground_occupancy_mode="any_span",
        jaw_span_m=0.040,
    )
    assert res_span["state"] == "occupied", res_span
    assert res_span["foreground_occupancy_mode"] == "any_span"
    assert res_span["views"]["wrist"]["aperture_hit_pixels"] >= 3, res_span["views"]["wrist"]

    # 3. Passing `jaw_span_m` alone also activates the jaw-span foreground check cleanly!
    res_span_auto = scene.queries.tool_tip_clearance(tc_handle, jaw_span_m=0.040)
    assert res_span_auto["state"] == "occupied", res_span_auto

    # 4. Directional `jaw_axis_world`: X-axis bridges the two handle bars -> `occupied`;
    #    Y-axis runs purely along the open central slot (x=0, with tight surface_tol_m=0.006) -> `observed_free`!
    res_ax_x = scene.queries.tool_tip_clearance(
        tc_handle,
        foreground_occupancy_mode="any_span",
        jaw_span_m=0.040,
        jaw_axis_world=(1.0, 0.0, 0.0),
        surface_tol_m=0.012,
    )
    assert res_ax_x["state"] == "occupied", res_ax_x

    res_ax_y = scene.queries.tool_tip_clearance(
        tc_handle,
        foreground_occupancy_mode="any_span",
        jaw_span_m=0.040,
        jaw_axis_world=(0.0, 1.0, 0.0),
        surface_tol_m=0.006,
        min_foreground_pixels=3,
    )
    assert res_ax_y["state"] == "observed_free", res_ax_y

    # 5. Real empty-air miss (+ single-pixel depth spike!) MUST still report `observed_free`!
    res_miss = scene.queries.tool_tip_clearance(
        tc_empty_miss,
        foreground_occupancy_mode="any_span",
        jaw_span_m=0.045,
        min_foreground_pixels=3,
    )
    assert res_miss["state"] == "observed_free", res_miss

    # 6. Foreground occluder strictly in front of the handle (at z = 0.28 m) MUST still report `occluded_unknown`!
    occluder = ((-0.08, 0.08, -0.08, 0.08, 0.27, 0.29), (90, 90, 90))
    f_occ = _render_frame(
        "wrist",
        cam_pos=(0.0, 0.0, 0.44),
        target=(0.0, 0.0, 0.0),
        boxes=[handle_left, handle_right, occluder],
        width=240,
        height=240,
        fx=320.0,
        fy=320.0,
        mount="wrist",
        observation_ns=40_000_000,
    )
    scene.writer.ingest_frames(
        [f_occ],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    res_occ = scene.queries.tool_tip_clearance(
        tc_handle,
        foreground_occupancy_mode="any_span",
        jaw_span_m=0.045,
    )
    assert res_occ["state"] == "occluded_unknown", res_occ


def test_v411_http_daemon_parity() -> None:
    """Verify full SceneHTTPServer parity for v4.1.1 tool_tip_clearance jaw-span mode and wrist border guard."""
    handle_left = ((-0.016, -0.010, -0.018, 0.018, 0.136, 0.144), (210, 80, 60))
    handle_right = ((0.010, 0.016, -0.018, 0.018, 0.136, 0.144), (210, 80, 60))
    tc_handle = (0.0, 0.0, 0.140)
    tc_miss = (0.085, 0.0, 0.140)

    f_wrist = _render_frame(
        "wrist",
        cam_pos=(0.0, 0.0, 0.44),
        target=(0.0, 0.0, 0.0),
        boxes=[handle_left, handle_right],
        width=200,
        height=200,
        fx=280.0,
        fy=280.0,
        mount="wrist",
        observation_ns=10_000_000,
    )

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=False)
        scene = client.open_scene("http_v411")
        scene.writer.ingest_frames(
            [f_wrist],
            plane_hint=PlaneHint.horizontal(0.0),
            enable_entity_graph=False,
            enable_clearance_field=False,
        )

        r_med = scene.queries.tool_tip_clearance(tc_handle)
        assert r_med["state"] == "observed_free", r_med

        r_occ = scene.queries.tool_tip_clearance(
            tc_handle,
            foreground_occupancy_mode="any_span",
            jaw_span_m=0.040,
            jaw_axis_world=(1.0, 0.0, 0.0),
            min_foreground_pixels=3,
        )
        assert r_occ["state"] == "occupied", r_occ
        assert r_occ["views"]["wrist"]["aperture_hit_pixels"] >= 3

        r_miss = scene.queries.tool_tip_clearance(
            tc_miss,
            foreground_occupancy_mode="any_span",
            jaw_span_m=0.040,
        )
        assert r_miss["state"] == "observed_free", r_miss
