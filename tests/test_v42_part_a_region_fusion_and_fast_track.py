"""EvidenceScene v4.2 Part A test suite: Persistent Per-Region Interior Fusion & Empty-Scene Fast Track.

Verifies over both ``SceneClient.in_process`` and remote ``SceneHTTPServer``:
- P0-1: ``merge_region_observation(region_id, frames, ...)`` fuses close-up/wrist interior observations
  into a registered ``ReceptacleModel3D`` so subsequent retracted fixed-camera frames occluded by tall
  rims preserve the cavity for ``propose_drop_slots``, ``verify_relocation``, ``entity_affordances``,
  and ``swept_clearance`` — while any newer unobstructed view observing the cavity empty immediately
  carves stale memory free (occlusion-honest!), plus ``clear_region_observation`` and ``reset()`` cleanup.
- Empty-scene ``track_step_fast`` returns a clean empty ok receipt instead of raising
  ``ValueError: commit_bundle requires at least one state mutation``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric import Capsule3D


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
) -> CalibratedRGBDFrame:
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
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.145, color=(85, 115, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def test_v42_p0_1_deep_bin_wrist_merge_persists_after_retract_and_carves_when_observed_empty() -> None:
    """P0-1: Wrist merge_region_observation persists past retracted fixed views, feeds all 3 queries, and carves when observed empty."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("deep_bin_fusion")

    # Tall-walled deep bin: low oblique fixed camera CANNOT see past the 14.5 cm front wall!
    bx0, bx1, by0, by1 = 0.08, 0.28, -0.10, 0.10
    bin_walls = _bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.016, rim_z=0.145)
    # Green cube resting deep on the bin floor (x=0.12..0.175, y=-0.025..0.03, z=0..0.05)
    green_cube = ((0.12, 0.175, -0.025, 0.030, 0.0, 0.050), (40, 215, 65))
    # Robot gripper hovering inside wrist FOV near (0.23, 0.05, 0.13) -> stripped by robot_link_capsules_world!
    gripper_box = ((0.215, 0.245, 0.035, 0.065, 0.115, 0.145), (70, 72, 78))
    robot_caps = [Capsule3D((0.23, 0.05, 0.115), (0.23, 0.05, 0.145), radius_m=0.028)]

    fixed_cam_pos = (0.18, -0.64, 0.24)
    fixed_cam_tgt = (0.18, 0.0, 0.06)
    wrist_peek_pos = (0.18, -0.02, 0.42)
    wrist_peek_tgt = (0.18, 0.0, 0.02)

    # 1. Initial fixed oblique observation (cavity completely occluded by tall front wall!)
    f_fix_0 = _render_frame(
        "fixed_oblique",
        cam_pos=fixed_cam_pos,
        target=fixed_cam_tgt,
        boxes=bin_walls,
        mount="head",
        observation_ns=10_000_000,
    )
    scene.writer.ingest_frames(
        [f_fix_0],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    scene.writer.register_receptacle(
        "deep_bin",
        mode="container",
        bounds_xy_m=(bx0, bx1, by0, by1),
        floor_z_m=0.0,
        rim_z_m=0.145,
        wall_peel_m=0.020,
    )

    # Before any wrist peek: fixed oblique camera is occluded -> MUST fail closed!
    slots_pre = scene.queries.propose_drop_slots("deep_bin", item_footprint_xy_m=(0.04, 0.04))
    assert slots_pre["decision"] == "occluded_unknown", slots_pre

    # 2. Wrist camera peeks empty deep_bin -> merge_region_observation captures baseline interior!
    f_wr_empty = _render_frame(
        "wrist",
        cam_pos=wrist_peek_pos,
        target=wrist_peek_tgt,
        boxes=bin_walls,
        mount="wrist",
        observation_ns=30_000_000,
    )
    m_before = scene.writer.merge_region_observation(
        "deep_bin",
        [f_wr_empty],
        observation_ns=30_000_000,
    )
    assert m_before["ok"] is True
    assert m_before["visible_cavity_fraction"] >= 0.80, m_before
    c_before = m_before["cursor"]

    # 3. Cube dropped inside deep_bin + wrist peeks (with robot gripper box stripped by capsules!)
    f_wr_cube = _render_frame(
        "wrist",
        cam_pos=wrist_peek_pos,
        target=wrist_peek_tgt,
        boxes=[*bin_walls, green_cube, gripper_box],
        mount="wrist",
        observation_ns=60_000_000,
    )
    m_cube = scene.writer.merge_region_observation(
        "deep_bin",
        [f_wr_cube],
        robot_link_capsules_world=robot_caps,
        observation_ns=60_000_000,
    )
    assert m_cube["ok"] is True
    assert m_cube["merged_voxel_count"] >= 20, m_cube
    assert len(m_cube["interior_entity_ids"]) == 1, f"Expected 1 interior cube (gripper stripped), got {m_cube}"
    interior_eid = m_cube["interior_entity_ids"][0]

    # 4. Wrist RETRACTS! Fixed oblique camera runs 2 new ingest_frames ticks (CANNOT see inside tall rim!)
    f_fix_retract = _render_frame(
        "fixed_oblique",
        cam_pos=fixed_cam_pos,
        target=fixed_cam_tgt,
        boxes=[*bin_walls, green_cube],
        mount="head",
        observation_ns=90_000_000,
    )
    # Sanity check: retracted fixed oblique camera truly sees 0 green cube pixels!
    green_px_fix = int(np.sum((f_fix_retract.rgb_u8[:, :, 1] > 180) & (f_fix_retract.rgb_u8[:, :, 0] < 90)))
    assert green_px_fix == 0, f"Expected fixed oblique camera to be blocked by tall bin rim, saw {green_px_fix} px"

    r_retract = scene.writer.ingest_frames(
        [f_fix_retract],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
    )

    # 4a. `propose_drop_slots` STILL succeeds using persisted region memory and avoids the green cube!
    slots_post = scene.queries.propose_drop_slots("deep_bin", item_footprint_xy_m=(0.04, 0.04))
    assert slots_post["decision"] == "ok" and len(slots_post["slots"]) >= 1, slots_post
    assert slots_post["metrics"]["used_merged_region_memory"] is True
    best_xy = slots_post["best_slot"]["drop_xyz_m"][:2]
    assert np.hypot(best_xy[0] - 0.1475, best_xy[1] - 0.0025) >= 0.030, slots_post["best_slot"]

    # Opt-out (`use_merged_region_memory=False`) cleanly reverts to strict live-only `occluded_unknown`
    slots_live_only = scene.queries.propose_drop_slots(
        "deep_bin", item_footprint_xy_m=(0.04, 0.04), use_merged_region_memory=False
    )
    assert slots_live_only["decision"] == "occluded_unknown", slots_live_only

    # 4b. `verify_relocation` STILL verifies the dropped cube inside deep_bin after wrist retracted!
    reloc = scene.queries.verify_relocation(
        "green_cube",
        region_id="deep_bin",
        before_cursor=c_before,
        at_cursor=r_retract["cursor"],
    )
    assert reloc["decision"] == "verified", reloc
    assert float(reloc["added_volume_cm3"]) >= 25.0, reloc

    # 4c. `entity_affordances` STILL synthesizes valid 6-DoF grasp on the rim-occluded interior cube!
    aff = scene.queries.entity_affordances(interior_eid, max_jaw_width_m=0.085)
    assert aff["best_proposal"] is not None, aff
    assert aff["metrics"]["used_merged_region_memory"] is True
    assert aff["metrics"]["merged_region_id"] == "deep_bin"
    assert aff["best_proposal"]["grasp_pose_4x4"] is not None

    # 4d. `swept_clearance` STILL blocks a trajectory intersecting the persisted interior cube!
    clr_blocked = scene.queries.swept_clearance(
        [(0.148, -0.04, 0.03), (0.148, 0.04, 0.03)],
        Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), 0.015),
    )
    assert clr_blocked["decision"] == "blocked", clr_blocked

    # 5. Epistemic honesty: a NEW unobstructed overhead view sees deep_bin EMPTY -> carves stale memory!
    f_overhead_empty = _render_frame(
        "fixed_overhead",
        cam_pos=(0.18, 0.0, 0.50),
        target=(0.18, 0.0, 0.0),
        boxes=bin_walls,
        mount="head",
        observation_ns=130_000_000,
    )
    r_empty = scene.writer.ingest_frames(
        [f_overhead_empty],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    reloc_empty = scene.queries.verify_relocation(
        "green_cube",
        region_id="deep_bin",
        before_cursor=c_before,
        at_cursor=r_empty["cursor"],
    )
    assert reloc_empty["decision"] == "not_present", reloc_empty
    assert float(reloc_empty["added_volume_cm3"]) < 3.0, reloc_empty

    # Stale ClearanceField interior cube voxels were positively carved free!
    clr_carved = scene.queries.swept_clearance(
        [(0.148, -0.02, 0.035), (0.148, 0.02, 0.035)],
        Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.015), 0.012),
        exclude_support_plane_m=0.015,
    )
    assert clr_carved["decision"] == "clear", clr_carved

    # 6. Explicit `clear_region_observation` and `reset()` cleanup!
    clr_reg = scene.writer.clear_region_observation("deep_bin")
    assert clr_reg["ok"] is True and clr_reg["cleared"] is True
    clr_reg_again = scene.writer.clear_region_observation("deep_bin")
    assert clr_reg_again["cleared"] is False

    # Re-merge then reset -> region memory must be cleared cleanly across epochs
    scene.writer.merge_region_observation("deep_bin", [f_wr_cube], robot_link_capsules_world=robot_caps)
    scene.reset(reason="epoch_clear_check")
    m_unknown = scene.writer.merge_region_observation("deep_bin", [f_wr_empty])
    assert m_unknown["ok"] is False and m_unknown["decision"] == "unknown_region"


def test_v42_track_step_fast_empty_scene_returns_clean_ok_receipt() -> None:
    """Empty-scene polish: track_step_fast with 0 entities returns clean empty ok receipt (never ValueError)."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("empty_fast_track")

    f_empty = _render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.55),
        target=(0.0, 0.0, 0.0),
        boxes=[],
        mount="head",
        observation_ns=10_000_000,
    )
    r0 = scene.writer.ingest_frames(
        [f_empty],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
        enable_tracking=True,
    )
    assert scene.queries.entity_states()["entity_states_3d"] == {}

    # Calling track_step_fast on empty scene (0 entities!) must NOT raise ValueError!
    tf = scene.writer.track_step_fast(
        [f_empty],
        observation_ns=43_000_000,
        stride=4,
    )
    assert tf["events"] == []
    assert tf["tracked_entities"] == {}
    assert tf["tracks"] == {}
    assert tf["cursor"]["revision"] == r0["cursor"]["revision"]
    assert tf["metrics"]["fast_path"] is True
    assert tf["metrics"]["empty_scene_noop"] is True


def test_v42_part_a_http_daemon_parity() -> None:
    """Verify full SceneHTTPServer parity for merge_region_observation, clear_region_observation, and empty track_step_fast."""
    bx0, bx1, by0, by1 = 0.08, 0.28, -0.10, 0.10
    bin_walls = _bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.016, rim_z=0.145)
    green_cube = ((0.12, 0.175, -0.025, 0.030, 0.0, 0.050), (40, 215, 65))

    f_empty = _render_frame("fixed", cam_pos=(0.0, -0.45, 0.55), target=(0.0, 0.0, 0.0), boxes=[], observation_ns=10_000_000)
    f_fix = _render_frame("fixed", cam_pos=(0.18, -0.64, 0.24), target=(0.18, 0.0, 0.06), boxes=bin_walls, observation_ns=20_000_000)
    f_wr_0 = _render_frame("wrist", cam_pos=(0.18, -0.02, 0.42), target=(0.18, 0.0, 0.02), boxes=bin_walls, mount="wrist", observation_ns=30_000_000)
    f_wr_1 = _render_frame("wrist", cam_pos=(0.18, -0.02, 0.42), target=(0.18, 0.0, 0.02), boxes=[*bin_walls, green_cube], mount="wrist", observation_ns=50_000_000)
    f_fix_after = _render_frame("fixed", cam_pos=(0.18, -0.64, 0.24), target=(0.18, 0.0, 0.06), boxes=[*bin_walls, green_cube], observation_ns=70_000_000)

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=False)
        scene = client.open_scene("http_v42_a")

        # 1. Empty-scene track_step_fast over HTTP
        scene.writer.ingest_frames([f_empty], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        tf = scene.writer.track_step_fast([f_empty], observation_ns=15_000_000)
        assert tf["events"] == [] and tf["tracked_entities"] == {} and tf["metrics"]["empty_scene_noop"] is True

        # 2. Deep-bin merge_region_observation -> retracted fixed ingest -> queries over HTTP
        scene.writer.ingest_frames([f_fix], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_clearance_field=True)
        scene.writer.register_receptacle("deep_bin", mode="container", bounds_xy_m=(bx0, bx1, by0, by1), floor_z_m=0.0, rim_z_m=0.145, wall_peel_m=0.020)
        mb = scene.writer.merge_region_observation("deep_bin", [f_wr_0], observation_ns=30_000_000)
        mc = scene.writer.merge_region_observation("deep_bin", [f_wr_1], observation_ns=50_000_000)
        assert mc["ok"] is True and len(mc["interior_entity_ids"]) == 1
        ieid = mc["interior_entity_ids"][0]

        ra = scene.writer.ingest_frames([f_fix_after], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_clearance_field=True)
        assert scene.queries.propose_drop_slots("deep_bin", item_footprint_xy_m=(0.04, 0.04))["decision"] == "ok"
        assert scene.queries.verify_relocation("green_cube", region_id="deep_bin", before_cursor=mb["cursor"], at_cursor=ra["cursor"])["decision"] == "verified"
        assert scene.queries.entity_affordances(ieid, max_jaw_width_m=0.085)["best_proposal"] is not None

        cl = scene.writer.clear_region_observation("deep_bin")
        assert cl["ok"] is True and cl["cleared"] is True
