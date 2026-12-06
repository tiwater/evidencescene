"""Regression tests for es-z8u (P0): Pillar 5 single-source truth, atomic ingest+tracking,
zero false-positive static intruders, historical retained-cursor verify_contact, and scene_id alignment.
"""

from __future__ import annotations

import numpy as np
import pytest

from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.contact_verification import verify_contact_against_evaluator
from evidencescene.spatial_relations import WorkspaceRegion3D
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import (
    RevisionConflict,
    SceneCursor,
    get_depth_verification_count,
    reset_depth_verification_count,
)
from evidencescene.volumetric import EntityMaskHint2D


def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - pos
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.99:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(1e-9, float(np.linalg.norm(right)))
    down = np.cross(fwd, right)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = pos
    return T


def _render_boxes_frame(
    camera_id: str,
    *,
    width: int = 160,
    height: int = 120,
    fx: float = 180.0,
    fy: float = 180.0,
    world_from_camera: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    table_z: float = 0.0,
    mount: str = "head",
) -> RGBDFrameInput:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    R = world_from_camera[:3, :3]
    o = world_from_camera[:3, 3]
    dirs_w = dirs_cam @ R.T

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 175, dtype=np.uint8)

    dz_w = dirs_w[:, :, 2]
    hit_plane = np.abs(dz_w) > 1e-7
    t_plane = np.where(hit_plane, (table_z - o[2]) / np.where(hit_plane, dz_w, 1.0), np.inf)
    valid_p = hit_plane & (t_plane > 0.05) & (t_plane < 2.5)
    depth = np.where(valid_p, t_plane, depth)

    for (x0, x1, y0, y1, z0, z1), color in boxes:
        tmin = np.full((height, width), 0.05, dtype=np.float64)
        tmax = np.full((height, width), 3.5, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = dirs_w[:, :, ax]
            o_ax = float(o[ax])
            safe = np.abs(d_ax) > 1e-9
            inv_d = np.where(safe, 1.0 / np.where(safe, d_ax, 1.0), 0.0)
            t1 = np.where(safe, (b0 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), -np.inf, np.inf))
            t2 = np.where(safe, (b1 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), np.inf, np.inf))
            tmin = np.maximum(tmin, np.minimum(t1, t2))
            tmax = np.minimum(tmax, np.maximum(t1, t2))
        hit = (tmax >= tmin) & (tmin < depth)
        if np.any(hit):
            depth = np.where(hit, tmin, depth)
            rgb[hit] = np.array(color, dtype=np.uint8)

    return RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=np.where(np.isfinite(depth), depth, np.nan).astype(np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=world_from_camera,
        mount=mount,
    )


def test_es_z8u_single_write_ingest_frames_serves_evaluator_affordance_and_projection() -> None:
    """Official Pillar 5 path: single rt.ingest_frames(...) immediately serves evaluator, affordance, contact & projection."""
    rt = EvidenceSceneRuntime("world", scene_id="robocasa_ep_001", voxel_size_m=0.008)
    assert rt.frame_id == "world"
    assert rt.scene_id == "robocasa_ep_001"
    assert rt.snapshot().cursor.scene_id == "robocasa_ep_001"

    ev = rt.create_relation_evaluator(patch_radius=1)
    assert ev.store is rt.store
    assert ev.scene_id == "robocasa_ep_001"
    # Private shadow-state split-brain MUST be eliminated
    assert not hasattr(ev, "_records_by_cursor")
    assert "_bound_entities" not in ev.__dict__
    assert "_regions" not in ev.__dict__
    assert "_latest_record" not in ev.__dict__

    T_top = _look_at_opencv((0.0, -0.32, 0.56), (0.0, 0.0, 0.03))
    box = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.07), (210, 55, 50))
    frame = _render_boxes_frame("head", world_from_camera=T_top, boxes=[box], mount="head")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    snap0 = rt.ingest_frames(
        [frame],
        clock_id="sim-clk",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
        enable_tracking=True,
        detect_intruders=True,
    )
    # Single atomic revision + 1 for surfels + semantic_views + entity_states_3d + clearance + 4D tracks!
    assert snap0["cursor"] == {"scene_id": "robocasa_ep_001", "epoch": 0, "revision": 1}
    assert "head" in rt.snapshot().semantic_views
    assert "tracking" in snap0
    assert snap0["tracking"]["cursor"] == snap0["cursor"]
    assert snap0["tracking"]["intruder_verdict"]["detected"] is False
    assert len(snap0["tracking"]["events"]) == 0
    assert len(snap0["entity_states_3d"]) == 1
    assert len(rt.snapshot().entity_tracks_4d) == 1

    # NO ev.register_baseline / NO ev.ingest_observations needed!
    # Project box top center (0.0, 0.0, 0.07) into camera pixel coordinates to bind_entity
    rec0 = ev._resolve_record(snap0["cursor"])
    assert rec0 is not None
    proj_uv = rec0.views["head"].project_world_to_pixel(np.array([0.0, 0.0, 0.07]))
    assert proj_uv is not None
    u_px, v_px = int(round(proj_uv[0])), int(round(proj_uv[1]))

    bound = ev.bind_entity("red_block", "head", (u_px, v_px))
    assert bound is not None
    assert abs(bound.world_xyz_m[2] - 0.07) <= 0.015

    # AffordanceAnalyzer(ev) immediately works AND reuses pinned VerifiedDepthBuffer (0 SHA-256)!
    analyzer = AffordanceAnalyzer(ev)
    reset_depth_verification_count()
    aff = analyzer.query_entity_affordances(
        "red_block",
        intent="grasp",
        decision_ns=110_000_000,
        decision_clock_id="sim-clk",
        maximum_age_ns=50_000_000,
    )
    assert aff.decision == "ready", aff
    assert aff.best_proposal is not None

    cont = ev.assess_surface_continuity("red_block")
    assert cont.status == "stationary", cont

    cor = ev.assess_approach_clearance((-0.18, 0.0, 0.16), (0.18, 0.0, 0.16), corridor_radius_m=0.025)
    assert cor.decision == "clear", cor
    assert get_depth_verification_count() == 0

    # Pure-geometry projection works on both runtime and evaluator and includes Pillar 1 entities
    proj_rt = rt.project_active_entities("head")
    proj_ev = ev.project_active_entities("head")
    assert any(e["entity_id"] == "red_block" for e in proj_rt["entities"])
    assert any(e["entity_id"] == "red_block" for e in proj_ev.to_dict()["entities"])

    # Second evaluator attached to the same runtime sees identical bound_entities & regions (zero split-brain)
    reg = WorkspaceRegion3D(
        region_id="counter",
        mode="support_surface",
        support_plane_z_m=0.0,
        floor_z_m=0.0,
        rim_z_m=0.0,
        outer_bounds_xy_m=(-0.25, 0.25, -0.25, 0.25),
        interior_bounds_xy_m=(-0.20, 0.20, -0.20, 0.20),
        center_xy_m=(0.0, 0.0),
        source_observation=rec0.supporting["head"],
    )
    ev.register_region(reg)
    ev2 = rt.create_relation_evaluator(patch_radius=1)
    assert "red_block" in ev2.bound_entities
    assert ev2.region("counter") == reg

    # Runtime reset atomically invalidates evaluator state & prior cursors
    rt.reset(reason="episode_end")
    assert ev.bound_entities == {}
    assert ev2.bound_entities == {}
    assert ev.regions == {}
    assert ev._latest_record is None
    with pytest.raises(RevisionConflict):
        ev.assess_surface_continuity("red_block", cursor=SceneCursor("robocasa_ep_001", 0, 1))


def test_es_z8u_atomic_ingest_with_tracking_and_zero_false_intruders_above_max_entities() -> None:
    """Cluttered >max_entities static scene and mask-assisted static background emit ZERO false intruders;
    genuinely new dynamic intruders ARE immediately detected.
    """
    # Overhead camera with wide view showing a 6x6 grid = 36 distinct static blocks (> default max_entities=32!)
    T_top = _look_at_opencv((0.0, -0.02, 1.05), (0.0, 0.0, 0.02))
    static_36: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = []
    xs = np.linspace(-0.30, 0.30, 6)
    ys = np.linspace(-0.25, 0.25, 6)
    for ix, cx in enumerate(xs):
        for iy, cy in enumerate(ys):
            col = (50 + (ix * 35) % 190, 50 + (iy * 35) % 190, 80 + ((ix + iy) * 25) % 160)
            static_36.append(((cx - 0.022, cx + 0.022, cy - 0.022, cy + 0.022, 0.0, 0.055), col))

    frame_36 = _render_boxes_frame(
        "overhead",
        width=240,
        height=180,
        fx=230.0,
        fy=230.0,
        world_from_camera=T_top,
        boxes=static_36,
    )
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    rt = EvidenceSceneRuntime("world", scene_id="cluttered_kitchen")
    s0 = rt.ingest_frames(
        [frame_36],
        clock_id="sim",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
        entity_graph_max_entities=12,  # Forces 24+ untracked static background blocks!
    )
    assert s0["cursor"]["revision"] == 1
    assert len(s0["entity_states_3d"]) == 12
    assert s0["tracking"]["intruder_verdict"]["detected"] is False, s0["tracking"]["intruder_verdict"]
    assert not any(e["kind"] == "intruder_interference" for e in s0["tracking"]["events"])

    # Re-feeding the exact same static frame into track_step AND ingest_frames(..., enable_tracking=True): ZERO false alarms!
    tr1 = rt.track_step([frame_36], clock_id="sim", observation_ns=133_000_000, detect_intruders=True)
    assert tr1.intruder_verdict.detected is False, tr1.intruder_verdict
    assert not any(e.kind == "intruder_interference" for e in tr1.events)

    s2 = rt.ingest_frames(
        [frame_36],
        clock_id="sim",
        observation_ns=166_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
        entity_graph_max_entities=12,
    )
    assert s2["cursor"]["revision"] == 3
    assert s2["tracking"]["intruder_verdict"]["detected"] is False, s2["tracking"]["intruder_verdict"]

    # Mask-assisted mode with unmasked static background appliance + genuinely NEW dynamic intruder
    T_cam = _look_at_opencv((0.0, -0.42, 0.58), (0.0, 0.0, 0.04))
    target_mug = ((-0.12, -0.06, -0.03, 0.03, 0.0, 0.08), (220, 45, 45))
    static_toaster = ((0.14, 0.24, -0.04, 0.04, 0.0, 0.11), (110, 115, 125))
    f_mask0 = _render_boxes_frame("head", width=160, height=120, fx=160.0, fy=160.0, world_from_camera=T_cam, boxes=[target_mug, static_toaster])
    # Mask ONLY target_mug (red pixels)
    mug_mask = (f_mask0.rgb_u8[:, :, 0] > 180) & (f_mask0.rgb_u8[:, :, 1] < 80)

    rt_m = EvidenceSceneRuntime("world", scene_id="mask_assisted_kitchen")
    sm0 = rt_m.ingest_frames(
        [f_mask0],
        clock_id="sim",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        mask_hints=[EntityMaskHint2D("head", mug_mask, hint_id="h0", source_id="sam", entity_id_hint="red_mug")],
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
    )
    assert sm0["cursor"]["revision"] == 1
    assert sm0["tracking"]["intruder_verdict"]["detected"] is False, sm0["tracking"]["intruder_verdict"]

    # Now a genuinely NEW human hand enters near red_mug at (0.01, 0.0, 0.09) -> MUST detect intruder_interference!
    intruder_hand = ((-0.02, 0.05, -0.03, 0.03, 0.04, 0.12), (210, 175, 145))
    f_intr = _render_boxes_frame(
        "head",
        width=160,
        height=120,
        fx=160.0,
        fy=160.0,
        world_from_camera=T_cam,
        boxes=[target_mug, static_toaster, intruder_hand],
    )
    sm1 = rt_m.ingest_frames(
        [f_intr],
        clock_id="sim",
        observation_ns=133_000_000,
        stride=1,
        plane_hint=plane,
        mask_hints=[EntityMaskHint2D("head", mug_mask, hint_id="h1", source_id="sam", entity_id_hint="red_mug")],
        enable_entity_graph=True,
        enable_clearance_field=False,
        enable_tracking=True,
        detect_intruders=True,
    )
    assert sm1["cursor"]["revision"] == 2
    assert sm1["tracking"]["intruder_verdict"]["detected"] is True, sm1["tracking"]["intruder_verdict"]
    assert any(
        e["kind"] == "intruder_interference" and e["entity_id"] == "red_mug"
        for e in sm1["tracking"]["events"]
    ), sm1["tracking"]["events"]


def test_es_z8u_verify_contact_reads_retained_historical_cursors_and_fails_closed_on_reset_or_eviction() -> None:
    """verify_contact / verify_contact_event read-only verifies retained historical cursors even after head advances."""
    rt = EvidenceSceneRuntime("world", scene_id="contact_hist", voxel_size_m=0.006, max_retained_rgbd_revisions=2)
    ev = rt.create_relation_evaluator()
    T_top = np.array(
        [
            [0.0, 1.0, 0.0, 0.30],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.70],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    box = ((0.26, 0.34, -0.04, 0.04, 0.0, 0.06), (210, 75, 55))
    f_box = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[box])
    f_empty = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[])

    # Rev 1: box present at z = 0.06 m
    s1 = rt.ingest_frames(
        [f_box],
        clock_id="sim",
        observation_ns=100_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    cur1 = s1["cursor"]
    assert cur1["revision"] == 1

    # Rev 2: separate track_step advances head revision past cur1!
    tr2 = rt.track_step([f_box], clock_id="sim", observation_ns=133_000_000)
    assert tr2.cursor.revision == 2

    # Rev 3: box removed -> tabletop empty at z = 0.0 m
    s3 = rt.ingest_frames(
        [f_empty],
        clock_id="sim",
        observation_ns=166_000_000,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    cur3 = s3["cursor"]
    assert cur3["revision"] == 3

    contact_at_box_top = {
        "contact_point_xyz_m": [0.30, 0.00, 0.061],
        "post_stop_state": "sustained_preload",
        "setpoint_lag_xyz_m": [0.0, 0.0, -0.004],
        "evidence_source": "simulator",
    }

    # Historical retained cursor rev 1 (box WAS present) MUST NOT throw RevisionConflict!
    hit_hist = rt.verify_contact(contact_at_box_top, expected_cursor=cur1)
    assert hit_hist["verdict"] == "expected_surface_contact", hit_hist
    assert hit_hist["consistent"] is True
    assert hit_hist["cursor"]["revision"] == 1

    hit_hist_kw = rt.verify_contact(contact_at_box_top, cursor=cur1)
    assert hit_hist_kw["verdict"] == "expected_surface_contact"
    assert hit_hist_kw["cursor"]["revision"] == 1

    hit_ev = verify_contact_against_evaluator(ev, contact_at_box_top, expected_cursor=cur1)
    assert hit_ev.verdict == "expected_surface_contact"
    assert hit_ev.cursor["revision"] == 1

    # Current cursor rev 3 (box REMOVED) detects free-space contradiction!
    free_now = rt.verify_contact(contact_at_box_top, expected_cursor=cur3)
    assert free_now["verdict"] == "unexpected_free_space_obstruction", free_now
    assert free_now["ray_free_contradiction"] is True
    assert free_now["cursor"]["revision"] == 3

    # Future / non-existent revision MUST fail closed with RevisionConflict
    with pytest.raises(RevisionConflict):
        rt.verify_contact(contact_at_box_top, expected_cursor={"scene_id": "contact_hist", "epoch": 0, "revision": 99})

    # Evicting rev 1 from RGB-D ring buffer (`max_retained_rgbd_revisions=2`) MUST fail closed with RevisionConflict!
    f_empty2 = _render_boxes_frame("overhead", world_from_camera=T_top, boxes=[])
    rt.ingest_frames([f_empty2], clock_id="sim", observation_ns=200_000_000, stride=1, plane_hint=plane)
    with pytest.raises(RevisionConflict):
        rt.verify_contact(contact_at_box_top, expected_cursor=cur1)

    # Epoch reset MUST fail closed with RevisionConflict on any prior-epoch cursor
    rt.reset(reason="episode_boundary")
    with pytest.raises(RevisionConflict):
        rt.verify_contact(contact_at_box_top, expected_cursor=cur3)
