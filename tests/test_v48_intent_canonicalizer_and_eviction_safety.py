"""ES v4.8 regression tests covering es-e1p (intent canonicalization) and es-wk8 (RGB-D byte-eviction safety).

1. `es-e1p`: Deterministic, task-neutral intent canonicalizer in `query_entity_affordances`
   routing aliases and descriptive phrases (`pick`, `rim_pinch`, `grasp the green bowl by its rim for nesting`,
   `pinch handle`, `pinch flat edge`, etc.) to `rim_pinch`, `handle_radial`, `thin_edge_pinch`,
   `spherical_deep_wrap`, and functional controls while preserving exact canonical intents and
   recording `metrics["intent"]` + `metrics["canonical_intent"]`.
2. `es-wk8`: Multi-camera RGB-D byte-budget eviction archives lightweight 5 mm receptacle
   baseline heightfields so `verify_relocation` / `mark_entity_relocated` succeed across 20+
   multi-camera steps without crashing; when no archived baseline exists for an evicted
   `before_cursor`, `verify_relocation` and `assess_local_roi_change` fail closed cleanly
   (never raising unhandled `RevisionConflict`), and pinned earlier cursors never alias
   evicted intermediate revisions.
3. Live `SceneHTTPServer` POSIX SHM + binary wire parity for both ES v4.8 fixes.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pytest

from evidencescene.affordance import AffordanceAnalyzer, canonicalize_affordance_intent
from evidencescene.client import SceneClient
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.spatial_state import RevisionConflict


def _look_at_world_from_camera(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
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


def _render_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    spheres: Sequence[tuple[tuple[float, float, float], float, tuple[int, int, int], str]] = (),
    cylinders: Sequence[tuple[tuple[float, float], float, float, float, float, tuple[int, int, int], str]] = (),
    floor_z: float = 0.0,
    width: int = 180,
    height: int = 140,
    fx: float = 220.0,
    fy: float = 220.0,
    mount: str = "head",
    observation_ns: int = 1_000_000,
    salt_px: int = 0,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast AABBs, spheres, and hollow/solid cylinders onto a planar tabletop."""
    T_wc = _look_at_world_from_camera(cam_pos, target)
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ T_wc[:3, :3].T
    o_w = T_wc[:3, 3]

    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 215, dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)
    labels: list[str] = []

    # Tabletop floor
    dz = d_w[..., 2]
    floor_ok = dz < -1e-6
    t_fl = np.where(floor_ok, (float(floor_z) - o_w[2]) / np.where(floor_ok, dz, -1.0), np.inf)
    fl_hit = floor_ok & (t_fl > 0.04) & (t_fl < t_best)
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (178, 174, 168)

    # AABBs
    for (x0, x1, y0, y1, z0, z1), color, lbl in boxes:
        lid = len(labels)
        labels.append(lbl)
        tmin = np.full((height, width), -np.inf, dtype=np.float64)
        tmax = np.full((height, width), np.inf, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = d_w[..., ax]
            safe_d = np.where(np.abs(d_ax) > 1e-12, d_ax, 1e-12)
            t0 = (b0 - o_w[ax]) / safe_d
            t1 = (b1 - o_w[ax]) / safe_d
            tmin = np.maximum(tmin, np.minimum(t0, t1))
            tmax = np.minimum(tmax, np.maximum(t0, t1))
        ok = (tmax >= np.maximum(tmin, 0.04)) & (tmin < t_best)
        t_best = np.where(ok, np.maximum(tmin, 0.04), t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    # Spheres (for domed fruit / spherical_deep_wrap tests)
    for (sx, sy, sz), rad, color, lbl in spheres:
        lid = len(labels)
        labels.append(lbl)
        oc = o_w - np.array([sx, sy, sz], dtype=np.float64)
        a = np.sum(d_w * d_w, axis=-1)
        b = 2.0 * np.sum(d_w * oc[None, None, :], axis=-1)
        c = float(np.dot(oc, oc) - rad * rad)
        disc = b * b - 4.0 * a * c
        valid = disc >= 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_s = (-b - sq) / np.maximum(2.0 * a, 1e-12)
        ok = valid & (t_s > 0.04) & (t_s < t_best)
        t_best = np.where(ok, t_s, t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    # Hollow or solid vertical cylinders: ((cx, cy), r_in, r_out, z0, z1, color, lbl)
    for (cx_c, cy_c), r_in, r_out, z0, z1, color, lbl in cylinders:
        lid = len(labels)
        labels.append(lbl)
        ox, oy = o_w[0] - cx_c, o_w[1] - cy_c
        dx_r, dy_r, dz_r = d_w[..., 0], d_w[..., 1], d_w[..., 2]
        # Top annular ring z = z1
        top_ok = dz_r < -1e-6
        t_top = np.where(top_ok, (z1 - o_w[2]) / np.where(top_ok, dz_r, -1.0), np.inf)
        px_t = ox + t_top * dx_r
        py_t = oy + t_top * dy_r
        r2_t = px_t * px_t + py_t * py_t
        hit_top = top_ok & (t_top > 0.04) & (t_top < t_best) & (r2_t >= r_in * r_in) & (r2_t <= r_out * r_out)
        t_best = np.where(hit_top, t_top, t_best)
        rgb[hit_top] = color
        hit_id[hit_top] = lid
        # Bottom interior floor (for hollow cylinders at z0 + 0.008)
        if r_in > 1e-4:
            z_fl_c = z0 + 0.008
            t_in = np.where(top_ok, (z_fl_c - o_w[2]) / np.where(top_ok, dz_r, -1.0), np.inf)
            px_i = ox + t_in * dx_r
            py_i = oy + t_in * dy_r
            r2_i = px_i * px_i + py_i * py_i
            hit_in = top_ok & (t_in > 0.04) & (t_in < t_best) & (r2_i <= r_in * r_in)
            t_best = np.where(hit_in, t_in, t_best)
            rgb[hit_in] = (max(0, color[0] - 25), max(0, color[1] - 25), max(0, color[2] - 25))
            hit_id[hit_in] = lid
        # Outer & inner cylindrical walls
        a2 = dx_r * dx_r + dy_r * dy_r
        b2 = 2.0 * (ox * dx_r + oy * dy_r)
        for r_wall in (r_out, r_in):
            if r_wall <= 1e-4:
                continue
            c2 = ox * ox + oy * oy - r_wall * r_wall
            disc = b2 * b2 - 4.0 * a2 * c2
            ok_d = (disc >= 0.0) & (a2 > 1e-12)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sign in (-1.0, 1.0):
                tw = (-b2 + sign * sq) / np.where(ok_d, 2.0 * a2, 1.0)
                zw = o_w[2] + tw * dz_r
                hw = ok_d & (tw > 0.04) & (tw < t_best) & (zw >= z0) & (zw <= z1)
                t_best = np.where(hw, tw, t_best)
                rgb[hw] = color
                hit_id[hw] = lid

    if salt_px:
        rgb[0, 0, 0] = int((salt_px * 37 + 11) % 251)
        rgb[0, 1, 1] = int((salt_px * 53 + 7) % 251)

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        min_depth_m=0.03,
        max_depth_m=2.5,
        mount=mount,
        observation_ns=int(observation_ns),
    )
    return frame, masks


def test_v48_es_e1p_intent_canonicalizer_aliases_and_all_synthesizers() -> None:
    """es-e1p (P1): canonicalize alias & natural-language intents while preserving exact canonical behavior."""
    # 1. Pure canonicalizer mapping table
    expected_map = {
        # Canonical tokens preserved verbatim
        "grasp": "grasp",
        "grasp_rim": "grasp_rim",
        "grasp_handle": "grasp_handle",
        "pour": "pour",
        "transport": "transport",
        "transport_liquid": "transport_liquid",
        "use": "use",
        "rotate_control": "rotate_control",
        "press_control": "press_control",
        # Control aliases & phrases
        "turn": "rotate_control",
        "rotate": "rotate_control",
        "rotate the stove dial": "rotate_control",
        "press": "press_control",
        "push": "press_control",
        "press the red power button": "press_control",
        # Forensic RoboColiseum phrases & common aliases
        "pick": "grasp",
        "rim_pinch": "grasp_rim",
        "grasp the green bowl by its rim for nesting": "grasp_rim",
        "grasp the bowl by its rim": "grasp_rim",
        "pinch the exposed pink cup handle": "grasp_handle",
        "pinch handle": "grasp_handle",
        "grasp exposed handle": "grasp_handle",
        "pinch the upper handle bridge": "grasp_handle",
        "pinch the flat coin across its exposed edges": "grasp",
        "pinch flat edge": "grasp",
        "lift the fruit": "grasp",
        "pour water from pitcher": "pour",
        "transport liquid carefully": "transport_liquid",
        "grasp mug by rim or handle": "grasp",
        "": "grasp",
    }
    for raw_i, exp_c in expected_map.items():
        assert canonicalize_affordance_intent(raw_i) == exp_c, f"{raw_i!r} -> {canonicalize_affordance_intent(raw_i)!r} != {exp_c!r}"

    # 2. End-to-end 3D synthesis across rim_pinch, handle_radial, thin_edge_pinch, spherical_deep_wrap, and controls
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        # (a) Hollow bowl -> rim_pinch across aliases & free-text phrases
        sc_bowl = client.open_scene("v48_e1p_bowl")
        f_bowl, m_bowl = _render_scene(
            "head",
            cam_pos=(0.0, -0.10, 0.56),
            target=(0.0, 0.0, 0.03),
            cylinders=[((0.0, 0.0), 0.056, 0.068, 0.0, 0.062, (60, 180, 90), "bowl")],
            observation_ns=1_000_000,
        )
        sc_bowl.writer.ingest_frames([f_bowl], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=False)
        ys_b, xs_b = np.nonzero(m_bowl["bowl"])
        sc_bowl.writer.bind_entity("green_bowl", camera_id="head", pixel_uv=(int(np.median(xs_b)), int(np.median(ys_b))))

        for raw_intent, exp_canon in (
            ("grasp", "grasp"),
            ("grasp_rim", "grasp_rim"),
            ("rim_pinch", "grasp_rim"),
            ("pick", "grasp"),
            ("grasp the green bowl by its rim for nesting", "grasp_rim"),
        ):
            ver = sc_bowl.queries.entity_affordances(
                "green_bowl",
                intent=raw_intent,
                prior_label_or_spec_id="bowl",
                max_jaw_width_m=0.080,
            )
            assert ver["decision"] == "ready", f"intent={raw_intent!r} failed: {ver}"
            assert ver["intent"] == raw_intent
            assert ver["metrics"]["intent"] == raw_intent
            assert ver["metrics"]["canonical_intent"] == exp_canon
            assert any(p["grasp_mode"] == "rim_pinch" for p in ver["proposals"]), ver["proposals"]

        # (b) Mug with protruding +X handle -> handle_radial across handle phrases
        sc_mug = client.open_scene("v48_e1p_mug")
        handle_box = ((0.038, 0.072, -0.010, 0.010, 0.025, 0.078), (225, 110, 165), "handle")
        f_mug, m_mug = _render_scene(
            "head",
            cam_pos=(0.0, -0.10, 0.56),
            target=(0.0, 0.0, 0.04),
            boxes=[handle_box],
            cylinders=[((0.0, 0.0), 0.030, 0.040, 0.0, 0.088, (225, 110, 165), "mug")],
            observation_ns=2_000_000,
        )
        sc_mug.writer.ingest_frames([f_mug], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=False)
        ys_m, xs_m = np.nonzero(m_mug["mug"])
        sc_mug.writer.bind_entity("pink_cup", camera_id="head", pixel_uv=(int(np.median(xs_m)), int(np.median(ys_m))))

        for raw_intent in (
            "grasp_handle",
            "pinch handle",
            "pinch the exposed pink cup handle",
            "grasp exposed handle",
            "pinch the upper handle bridge",
        ):
            ver = sc_mug.queries.entity_affordances("pink_cup", intent=raw_intent)
            assert ver["decision"] == "ready", f"intent={raw_intent!r} failed: {ver}"
            assert ver["metrics"]["intent"] == raw_intent
            assert ver["metrics"]["canonical_intent"] == "grasp_handle"
            assert ver["best_proposal"]["affordance_type"] == "grasp_handle", ver["best_proposal"]
            assert ver["best_proposal"]["grasp_mode"] == "handle_radial"

        # (c) Thin flat coin / disk -> thin_edge_pinch across edge-pinch phrases
        sc_coin = client.open_scene("v48_e1p_coin")
        coin_box = ((-0.016, 0.016, -0.016, 0.016, 0.0, 0.012), (225, 195, 70), "coin")
        f_coin, m_coin = _render_scene(
            "head",
            cam_pos=(0.0, -0.06, 0.42),
            target=(0.0, 0.0, 0.006),
            boxes=[coin_box],
            observation_ns=3_000_000,
        )
        sc_coin.writer.ingest_frames([f_coin], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=False)
        ys_c, xs_c = np.nonzero(m_coin["coin"])
        sc_coin.writer.bind_entity("gold_coin", camera_id="head", pixel_uv=(int(np.median(xs_c)), int(np.median(ys_c))))

        for raw_intent in ("pinch the flat coin across its exposed edges", "pinch flat edge", "pick"):
            ver = sc_coin.queries.entity_affordances("gold_coin", intent=raw_intent)
            assert ver["decision"] == "ready", f"intent={raw_intent!r} failed: {ver}"
            assert ver["metrics"]["intent"] == raw_intent
            assert ver["metrics"]["canonical_intent"] == "grasp"
            assert any(p["grasp_mode"] == "thin_edge_pinch" for p in ver["proposals"]), ver["proposals"]

        # (d) Domed spherical fruit -> spherical_deep_wrap with `pick` / `lift the apple`
        sc_fruit = client.open_scene("v48_e1p_fruit")
        f_fruit, m_fruit = _render_scene(
            "head",
            cam_pos=(0.0, -0.10, 0.50),
            target=(0.0, 0.0, 0.03),
            spheres=[((0.0, 0.0, 0.032), 0.032, (210, 50, 45), "apple")],
            observation_ns=4_000_000,
        )
        sc_fruit.writer.ingest_frames([f_fruit], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=False)
        ys_f, xs_f = np.nonzero(m_fruit["apple"])
        sc_fruit.writer.bind_entity("red_apple", camera_id="head", pixel_uv=(int(np.median(xs_f)), int(np.median(ys_f))))

        for raw_intent in ("pick", "lift the apple"):
            ver = sc_fruit.queries.entity_affordances("red_apple", intent=raw_intent)
            assert ver["decision"] == "ready", f"intent={raw_intent!r} failed: {ver}"
            assert ver["metrics"]["canonical_intent"] == "grasp"
            assert any(p["grasp_mode"] == "spherical_deep_wrap" for p in ver["proposals"]), ver["proposals"]

        # (e) Existing functional controls (`turn`, `press`) keep exact behavior & record canonical_intent
        ev_c = svc._scenes["v48_e1p_coin"].evaluator
        an_c = AffordanceAnalyzer(ev_c)
        ctrl_pts = np.array([[0.0, 0.0, 0.012], [0.005, 0.0, 0.012], [-0.005, 0.0, 0.012], [0.0, 0.005, 0.012]], dtype=np.float64)
        v_turn = an_c.query_entity_affordances("gold_coin", intent="turn", part_regions_3d={"knob": ctrl_pts})
        assert v_turn.decision == "ready" and v_turn.best_proposal is not None
        assert v_turn.best_proposal.affordance_type == "rotate_control"
        assert v_turn.metrics["intent"] == "turn" and v_turn.metrics["canonical_intent"] == "rotate_control"

        v_press = an_c.query_entity_affordances("gold_coin", intent="press", part_regions_3d={"button": ctrl_pts})
        assert v_press.decision == "ready" and v_press.best_proposal is not None
        assert v_press.best_proposal.affordance_type == "press_control"
        assert v_press.metrics["intent"] == "press" and v_press.metrics["canonical_intent"] == "press_control"
    finally:
        client.close()


def test_v48_es_wk8_byte_eviction_archived_baselines_fail_closed_and_no_pin_aliasing() -> None:
    """es-wk8 (P1): byte-evicted before_cursor evaluates via archived baselines or fails closed (never RevisionConflict)."""
    # Multi-camera (head + wrist, 180x140x7B ~ 176 KB/frame -> ~353 KB/ingest):
    # Setting max_retained_rgbd_bytes = 2_200_000 evicts older revisions after ~6 ingests (well below max_revisions=32!)
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        bx0, bx1, by0, by1 = 0.14, 0.34, -0.09, 0.09
        wt = 0.015
        slot_walls = [
            ((bx0, bx1, by0, by0 + wt, 0.0, 0.075), (90, 120, 165), "w0"),
            ((bx0, bx1, by1 - wt, by1, 0.0, 0.075), (90, 120, 165), "w1"),
            ((bx0, bx0 + wt, by0 + wt, by1 - wt, 0.0, 0.075), (90, 120, 165), "w2"),
            ((bx1 - wt, bx1, by0 + wt, by1 - wt, 0.0, 0.075), (90, 120, 165), "w3"),
        ]
        coin_outside = ((-0.08, -0.04, -0.02, 0.02, 0.0, 0.036), (230, 185, 55), "coin")
        coin_inside = ((0.22, 0.26, -0.02, 0.02, 0.0, 0.038), (230, 185, 55), "coin")

        sc = client.open_scene(
            "v48_wk8_byte_evict",
            max_retained_rgbd_revisions=32,
            max_retained_rgbd_bytes=2_200_000,
        )

        def _two_cam(boxes_arg, ts_ns: int, salt: int):
            f_h, m_h = _render_scene(
                "head",
                cam_pos=(0.12, -0.34, 0.56),
                target=(0.18, 0.0, 0.03),
                boxes=boxes_arg,
                mount="head",
                observation_ns=ts_ns,
                salt_px=salt,
            )
            f_w, _ = _render_scene(
                "wrist",
                cam_pos=(0.24, -0.04, 0.48),
                target=(0.24, 0.0, 0.02),
                boxes=boxes_arg,
                mount="wrist",
                observation_ns=ts_ns,
                salt_px=salt + 100,
            )
            return [f_h, f_w], m_h

        # Step 1: initial empty slot + coin outside; pin rev 1 to also test non-aliasing of later evicted cursors!
        fr1, m1 = _two_cam(slot_walls + [coin_outside], 1_000_000, salt=1)
        r1 = sc.writer.ingest_frames(fr1, plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)
        sc.pin_cursor(r1["cursor"], label="pin_rev1")
        sc.writer.register_receptacle(
            "coin_slot",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.075,
            wall_peel_m=0.016,
        )

        # Step 5: pre-place baseline cursor (rev 5) + metadata-only bind cursor sharing step 5's observations!
        pre_place_cur = None
        pre_place_meta_cur = None
        for step in range(2, 6):
            frs, ms = _two_cam(slot_walls + [coin_outside], step * 1_000_000, salt=step)
            res = sc.writer.ingest_frames(frs, plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)
            if step == 5:
                pre_place_cur = res["cursor"]
                ys_c, xs_c = np.nonzero(ms["coin"])
                bind_res = sc.writer.bind_entity("coin", camera_id="head", pixel_uv=(int(np.median(xs_c)), int(np.median(ys_c))))
                pre_place_meta_cur = bind_res["cursor"]
        assert pre_place_cur is not None and pre_place_meta_cur is not None

        # Steps 6..20: 15 more multi-camera ingests -> byte-evicts step 5 well before max_retained_rgbd_revisions=32!
        for step in range(6, 21):
            frs, _ = _two_cam(slot_walls + [coin_outside], step * 1_000_000, salt=step)
            sc.writer.ingest_frames(frs, plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)

        rt = svc._scenes["v48_wk8_byte_evict"].runtime
        ev = svc._scenes["v48_wk8_byte_evict"].evaluator
        stats = rt.rgbd_retention_stats()
        assert stats["evicted_for_bytes"] >= 5, stats
        assert stats["retained_bytes"] <= 2_200_000, stats
        assert stats["archived_region_baselines"] >= 5, stats
        # Confirm step 5 raw RGB-D was truly evicted (and NOT aliased to pinned rev 1!)
        assert ev._resolve_record(pre_place_cur) is None

        # (a1) Before placing coin: verify_relocation against evicted pre_place_cur returns honest `not_present` (zero crash!)
        v_empty = sc.queries.verify_relocation("coin", region_id="coin_slot", before_cursor=pre_place_cur)
        assert v_empty["decision"] == "not_present", v_empty
        assert v_empty["metrics"]["before_cursor_rgbd_evicted"] is True
        assert v_empty["metrics"]["before_cursor_baseline_source"] == "archived_region_heightfield"

        # (a2) Place coin into `coin_slot`: verify_relocation with evicted pre_place_cur & metadata cursor BOTH verify!
        fr_placed, _ = _two_cam(slot_walls + [coin_inside], 25_000_000, salt=25)
        sc.writer.ingest_frames(fr_placed, plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)

        v_ok = sc.queries.verify_relocation("coin", region_id="coin_slot", before_cursor=pre_place_cur)
        assert v_ok["decision"] == "verified", v_ok
        assert v_ok["added_volume_cm3"] >= 12.0, v_ok
        assert v_ok["metrics"]["before_cursor_rgbd_evicted"] is True
        assert v_ok["metrics"]["before_cursor_baseline_source"] == "archived_region_heightfield"

        v_meta = sc.queries.verify_relocation("coin", region_id="coin_slot", before_cursor=pre_place_meta_cur)
        assert v_meta["decision"] == "verified", v_meta
        assert v_meta["metrics"]["before_cursor_rgbd_evicted"] is True
        assert v_meta["metrics"]["before_cursor_baseline_source"] == "archived_region_heightfield"

        lc_res = sc.writer.mark_entity_relocated(
            "coin",
            region_id="coin_slot",
            before_cursor=pre_place_cur,
            whole_cavity_verify=True,
        )
        assert lc_res["lifecycle"]["state"] == "relocated_verified", lc_res

        # (b1) Unregistered target_xyz_m with evicted before_cursor -> fail closed `unknown` (NEVER unhandled RevisionConflict!)
        v_unreg = sc.queries.verify_relocation("coin", target_xyz_m=(0.24, 0.0, 0.02), before_cursor=pre_place_cur)
        assert v_unreg["decision"] == "unknown", v_unreg
        assert v_unreg["reason"] == "before_cursor_evicted"
        assert "before_cursor_rgbd" in v_unreg["missing_evidence"]
        assert v_unreg["reobservation_hint"] is not None
        assert v_unreg["metrics"]["before_cursor_evicted"] is True

        # (b2) Late-registered receptacle AFTER pre_place_cur was already evicted -> fail closed `unknown` (no wrong baseline!)
        sc.writer.register_receptacle(
            "late_slot",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.075,
            wall_peel_m=0.016,
        )
        v_late = sc.queries.verify_relocation("coin", region_id="late_slot", before_cursor=pre_place_cur)
        assert v_late["decision"] == "unknown", v_late
        assert v_late["reason"] == "before_cursor_evicted"
        assert "before_cursor_rgbd" in v_late["missing_evidence"]

        # (c) assess_local_roi_change on evicted pre_place_cur MUST fail closed & NOT alias pinned rev 1!
        roi_rt = sc.queries.local_roi_change((0.24, 0.0, 0.02), 0.04, before_cursor=pre_place_cur)
        assert roi_rt["decision"] == "unavailable", roi_rt
        assert roi_rt["reason"] == "evicted_rgbd_views_for_cursor"
        assert "before_cursor_rgbd" in roi_rt["missing_evidence"]
        assert roi_rt["metrics"]["before_cursor_evicted"] is True

        roi_ev = ev.assess_local_roi_change((0.24, 0.0, 0.02), 0.04, before_cursor=ev._coerce_cursor(pre_place_cur))
        assert roi_ev.decision == "unknown", roi_ev
        assert roi_ev.reason == "before_cursor_evicted"
        assert "before_cursor_rgbd" in roi_ev.missing_evidence

        # (d) Cross-epoch reset cursor STILL enforces RevisionConflict once the new epoch has live observations
        sc.reset(reason="v48_epoch_boundary")
        fr_new, _ = _two_cam(slot_walls + [coin_inside], 30_000_000, salt=30)
        sc.writer.ingest_frames(fr_new, plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)
        with pytest.raises(RevisionConflict):
            sc.queries.verify_relocation("coin", target_xyz_m=(0.24, 0.0, 0.02), before_cursor=pre_place_cur)
        with pytest.raises(RevisionConflict):
            sc.queries.local_roi_change((0.24, 0.0, 0.02), 0.04, before_cursor=pre_place_cur)
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [False, True])
def test_v48_http_shm_and_binary_wire_parity(use_shm: bool) -> None:
    """Live SceneHTTPServer POSIX SHM & binary wire parity for ES v4.8 (es-e1p + es-wk8)."""
    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            # 1. es-e1p over HTTP: natural-language rim & thin-edge intents
            sc_aff = client.open_scene(f"v48_http_e1p_{int(use_shm)}")
            f_bowl, m_bowl = _render_scene(
                "head",
                cam_pos=(0.0, -0.10, 0.56),
                target=(0.0, 0.0, 0.03),
                cylinders=[((0.0, 0.0), 0.056, 0.068, 0.0, 0.062, (60, 180, 90), "bowl")],
                observation_ns=1_000_000,
            )
            sc_aff.writer.ingest_frames([f_bowl], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=False)
            ys_b, xs_b = np.nonzero(m_bowl["bowl"])
            sc_aff.writer.bind_entity("bowl_http", camera_id="head", pixel_uv=(int(np.median(xs_b)), int(np.median(ys_b))))

            ver_rim = sc_aff.queries.entity_affordances(
                "bowl_http",
                intent="grasp the bowl by its rim",
                prior_label_or_spec_id="bowl",
                max_jaw_width_m=0.080,
            )
            assert ver_rim["decision"] == "ready", ver_rim
            assert ver_rim["metrics"]["intent"] == "grasp the bowl by its rim"
            assert ver_rim["metrics"]["canonical_intent"] == "grasp_rim"
            assert any(p["grasp_mode"] == "rim_pinch" for p in ver_rim["proposals"])

            # 2. es-wk8 over HTTP: byte-evicted before_cursor -> archived verified + unregistered fail-closed unknown
            bx0, bx1, by0, by1 = 0.14, 0.34, -0.09, 0.09
            wt = 0.015
            walls = [
                ((bx0, bx1, by0, by0 + wt, 0.0, 0.075), (90, 120, 165), "w0"),
                ((bx0, bx1, by1 - wt, by1, 0.0, 0.075), (90, 120, 165), "w1"),
                ((bx0, bx0 + wt, by0 + wt, by1 - wt, 0.0, 0.075), (90, 120, 165), "w2"),
                ((bx1 - wt, bx1, by0 + wt, by1 - wt, 0.0, 0.075), (90, 120, 165), "w3"),
            ]
            coin_in = ((0.22, 0.26, -0.02, 0.02, 0.0, 0.038), (230, 185, 55), "coin")
            sc_ev = client.open_scene(
                f"v48_http_wk8_{int(use_shm)}",
                max_retained_rgbd_revisions=32,
                max_retained_rgbd_bytes=1_100_000,
            )
            f0, _ = _render_scene(
                "head",
                cam_pos=(0.24, -0.06, 0.50),
                target=(0.24, 0.0, 0.02),
                boxes=walls,
                observation_ns=1_000_000,
                salt_px=1,
            )
            r0 = sc_ev.writer.ingest_frames([f0], plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)
            sc_ev.writer.register_receptacle(
                "slot_http",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.075,
                wall_peel_m=0.016,
            )
            before_cur = r0["cursor"]
            for step in range(2, 14):
                fs, _ = _render_scene(
                    "head",
                    cam_pos=(0.24, -0.06, 0.50),
                    target=(0.24, 0.0, 0.02),
                    boxes=walls,
                    observation_ns=step * 1_000_000,
                    salt_px=step,
                )
                sc_ev.writer.ingest_frames([fs], plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)
            f_after, _ = _render_scene(
                "head",
                cam_pos=(0.24, -0.06, 0.50),
                target=(0.24, 0.0, 0.02),
                boxes=walls + [coin_in],
                observation_ns=20_000_000,
                salt_px=20,
            )
            sc_ev.writer.ingest_frames([f_after], plane_hint=PlaneHint.horizontal(0.0), stride=2, enable_clearance_field=False)

            v_arch = sc_ev.queries.verify_relocation("coin", region_id="slot_http", before_cursor=before_cur)
            assert v_arch["decision"] == "verified", v_arch
            assert v_arch["metrics"]["before_cursor_rgbd_evicted"] is True
            assert v_arch["metrics"]["before_cursor_baseline_source"] == "archived_region_heightfield"

            v_fc = sc_ev.queries.verify_relocation("coin", target_xyz_m=(0.24, 0.0, 0.02), before_cursor=before_cur)
            assert v_fc["decision"] == "unknown", v_fc
            assert v_fc["reason"] == "before_cursor_evicted"
            assert "before_cursor_rgbd" in v_fc["missing_evidence"]

            roi_fc = sc_ev.queries.local_roi_change((0.24, 0.0, 0.02), 0.04, before_cursor=before_cur)
            assert roi_fc["decision"] == "unavailable", roi_fc
            assert roi_fc["reason"] == "evicted_rgbd_views_for_cursor"
            assert roi_fc["metrics"]["before_cursor_evicted"] is True
        finally:
            client.close()
