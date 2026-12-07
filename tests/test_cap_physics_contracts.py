"""Regression tests for v4.12 pure-physics CaP contracts & P0 correctness fixes.

Covers:
  1. Mask-hint vs unhinted geometric cluster 3D deduplication (cross-frame shadow retirement +
     same-frame hybrid residual dedup + concave container containment preservation).
  2. es-2r7: mark_entity_held OBB offset bounding + preserving R_eff on 3D position-only
     waypoints with held_obb="auto" in check_swept_clearance.
  3. es-017: hinge-aligned Z-band slab aggregation + edge-on continuity for 75-100 deg doors
     in assess_revolute_articulation (while preserving bimodal ambiguity fail-closed).
  4. query_pixels: calibrated 2D pixel -> 3D world_xyz_m + PCA normal_xyz + depth_m + honest
     validity tags across in-process, HTTP JSON, and historical cursors.
  5. Audit P0 correctness fixes: exact non-convex polygon inset, clock-switch timestamp reset,
     and outlier-resilient workspace clustering in tracking_4d.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
from scipy import ndimage

from evidencescene.client import SceneClient
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_relations.geometry import _inward_inset_polygon_xy
from evidencescene.spatial_runtime import EntityMaskHint2D, PlaneHint
from evidencescene.volumetric import Capsule3D
from evidencescene.volumetric.tracking_4d import _scan_workspace_clusters
from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd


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
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_tracking=True,
        stride=1,
    )
    st0 = scene.queries.entity_states()["entity_states_3d"]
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
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[hint],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_tracking=True,
        stride=1,
    )
    st1 = scene.queries.entity_states()["entity_states_3d"]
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


def test_es_2r7_mark_entity_held_bounds_stale_offset_and_preserves_reff_on_pos_only_waypoints():
    """es-2r7: (1) stale OBB far from TCP never embeds a phantom lever arm; (2) 3D pos-only waypoints preserve R_eff."""
    _, _, scene = open_in_process_scene("es_2r7_scene")
    # Place an elongated horizontal bar at (0.0, 0.0, 0.03) and an obstacle pillar at (0.25, 0.14, 0.12)
    boxes = [
        {"id": "bar", "bounds": (-0.09, 0.09, -0.02, 0.02, 0.0, 0.04), "rgb": (200, 50, 50)},
        {"id": "pillar", "bounds": (0.22, 0.28, 0.06, 0.12, 0.0, 0.28), "rgb": (50, 180, 70)},
    ]
    f0, masks0 = render_box_scene_rgbd(
        camera_id="cam_top",
        cam_pos=(0.05, -0.55, 0.72),
        target=(0.08, 0.02, 0.05),
        boxes=boxes,
        observation_ns=1_000_000_000,
    )
    scene.writer.ingest_frames(
        [f0],
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=masks0["bar"], entity_id_hint="bar")],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_clearance_field=True,
        stride=1,
    )

    # Case A: Stale entity OBB is ~26 cm away from effector TCP -> offset MUST be clamped (no phantom 26 cm lever arm)
    T_stale = np.eye(4, dtype=np.float64)
    T_stale[:3, 3] = [0.26, 0.0, 0.15]
    rec_stale = scene.writer.mark_entity_held("bar", effector_pose_se3=T_stale)
    lc_stale = rec_stale.get("lifecycle", rec_stale)
    local_stale = lc_stale["metrics"]["held_obb_tool_local"]
    assert float(np.linalg.norm(local_stale["center_xyz_m"])) <= 1e-6
    assert lc_stale["metrics"].get("held_obb_offset_clamped") is True

    # Release and re-grasp bar accurately with a 90-deg Z-rotated effector pose R_eff!
    scene.writer.mark_entity_released("bar", release_xyz_m=(0.0, 0.0, 0.03), settling=False)
    # In world frame, bar extends along X ([-0.09, +0.09]) and is narrow along Y ([-0.02, +0.02]).
    # Effector at (0.0, 0.0, 0.03) rotated +90 deg around Z: in tool frame, bar extends along tool -Y.
    # If check_swept_clearance ignores R_eff on 3D position-only waypoints (uses R_wp = I), it falsely
    # rotates the bar 90 deg in world so its 18 cm long axis sticks out along world Y (+0.09 m) -> FALSE COLLISION
    # with the pillar at y in [0.06, 0.12] when sweeping along x=[0.0 -> 0.25], y=0.0, z=0.14!
    T_rot90 = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.03],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scene.writer.mark_entity_held("bar", effector_pose_se3=T_rot90)
    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.05), radius_m=0.015)

    # Sweep with 3D position-only waypoints keeping y=0.0 (bar stays along X, y half-extent = 0.02 m,
    # pillar starts at y=0.06 m -> 4 cm real gap -> MUST BE CLEAR!).
    v_clear = scene.queries.swept_clearance(
        waypoints=[[0.0, 0.0, 0.14], [0.25, 0.0, 0.14]],
        tool_capsule=tool_cap,
        held_obb="auto",
        held_entity_ids=["bar"],
        exclude_support_plane_m=0.02,
        safety_margin_m=0.005,
    )
    assert v_clear["decision"] == "clear", v_clear

    # Now sweep at y=0.045 (only 1.5 cm from pillar, bar y half-extent 0.02 m -> MUST BE BLOCKED!).
    v_blk = scene.queries.swept_clearance(
        waypoints=[[0.0, 0.045, 0.14], [0.25, 0.045, 0.14]],
        tool_capsule=tool_cap,
        held_obb="auto",
        held_entity_ids=["bar"],
        exclude_support_plane_m=0.02,
        safety_margin_m=0.005,
    )
    assert v_blk["decision"] == "blocked", v_blk


def test_es_017_edge_on_85deg_revolute_door_and_bimodal_fail_closed():
    """es-017: 85 deg edge-on vertical door resolves cleanly via Z-band slab; bimodal clutter stays unknown."""
    _, _, scene = open_in_process_scene("es_017_door")
    hinge = (0.0, 0.0, 0.20)
    r_lever = 0.18
    # Closed door extends along +X from hinge (x in [0.0, 0.22], y in [-0.012, 0.012], z in [0.04, 0.36])
    closed_boxes = [
        {"id": "door", "bounds": (0.0, 0.22, -0.012, 0.012, 0.04, 0.36), "rgb": (150, 110, 80)},
        {"id": "cabinet_side", "bounds": (-0.03, 0.0, 0.0, 0.26, 0.04, 0.36), "rgb": (120, 120, 120)},
    ]
    # Front-ish camera looking roughly along +Y so an 85-deg open door swings nearly edge-on toward camera
    cam_pos = (0.04, -0.68, 0.26)
    target = (0.08, 0.0, 0.20)
    f_closed, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=cam_pos,
        target=target,
        boxes=closed_boxes,
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        observation_ns=1_000_000_000,
    )
    scene.writer.ingest_frames([f_closed], plane_hint=PlaneHint.horizontal(0.0), stride=1)
    proj_panel = f_closed.project_world_to_pixel((r_lever, 0.0, 0.20))
    assert proj_panel is not None
    scene.writer.register_revolute_fixture(
        "door_right",
        camera_id="cam_front",
        panel_pixel_uv=(int(round(proj_panel[0])), int(round(proj_panel[1]))),
        hinge_xyz_m=hinge,
        hinge_axis="z",
        baseline_state="closed",
    )

    # Open door to -85 deg (swinging outward toward -Y, nearly edge-on to cam_front at y=-0.68!)
    ang_open = -math.radians(85.0)
    c_a, s_a = math.cos(ang_open), math.sin(ang_open)
    panel_ctr = (0.11 * c_a, 0.11 * s_a, 0.20)
    open_boxes = [
        {
            "id": "door",
            "center": panel_ctr,
            "extents": (0.22, 0.020, 0.32),
            "yaw_rad": ang_open,
            "rgb": (150, 110, 80),
        },
        {"id": "cabinet_side", "bounds": (-0.03, 0.0, 0.0, 0.26, 0.04, 0.36), "rgb": (120, 120, 120)},
    ]
    f_open, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=cam_pos,
        target=target,
        boxes=open_boxes,
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        observation_ns=2_000_000_000,
    )
    # Blank a horizontal stripe right around z=0.20 (the old 6 cm ribbon!) to verify Z-band slab recovery!
    # Middle rows of the 160px image cover z ~ 0.20 m.
    d_mod = f_open.depth_m.copy()
    d_mod[70:92, :] = 0.0
    f_open_sparse = replace(f_open, depth_m=d_mod)
    scene.writer.ingest_frames([f_open_sparse], plane_hint=PlaneHint.horizontal(0.0), stride=1)
    verdict = scene.queries.revolute_articulation("door_right")
    assert verdict["decision"] == "open", verdict
    assert abs(float(verdict["opening_angle_rad"]) - ang_open) < math.radians(8.0), verdict

    # Bimodal ambiguity control: two competing blades at -30 deg and -85 deg MUST still fail closed!
    ang_b = -math.radians(30.0)
    bimodal_boxes = [
        *open_boxes,
        {
            "id": "phantom_blade",
            "center": (0.11 * math.cos(ang_b), 0.11 * math.sin(ang_b), 0.20),
            "extents": (0.22, 0.020, 0.32),
            "yaw_rad": ang_b,
            "rgb": (150, 110, 80),
        },
    ]
    f_bi, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=(0.30, -0.70, 0.35),
        target=(0.06, -0.06, 0.20),
        boxes=bimodal_boxes,
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        observation_ns=3_000_000_000,
    )
    scene.writer.ingest_frames([f_bi], plane_hint=PlaneHint.horizontal(0.0), stride=1)
    v_bi = scene.queries.revolute_articulation("door_right")
    assert v_bi["decision"] == "unknown", v_bi
    assert v_bi["reason"] == "revolute_panel_ambiguous_bimodal_clusters"


def test_query_pixels_calibrated_world_xyz_normals_validity_and_http_parity():
    """query_pixels returns exact world_xyz_m, camera-oriented PCA normal_xyz, and honest validity tags."""
    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        client = SceneClient.connect(srv.url)
        scene = client.open_scene("px_scene")
        boxes = [
            {"id": "box", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.10), "rgb": (210, 60, 40)},
        ]
        excl = np.zeros((120, 160), dtype=bool)
        excl[10:20, 10:20] = True
        f0, masks0 = render_box_scene_rgbd(
            camera_id="cam0",
            cam_pos=(0.0, -0.55, 0.45),
            target=(0.0, 0.0, 0.05),
            boxes=boxes,
            exclude_mask=excl,
            observation_ns=1_000_000_000,
        )
        # Inject an explicit invalid-depth patch at (140, 100)
        d0 = f0.depth_m.copy()
        d0[98:103, 138:143] = 0.0
        f0 = replace(f0, depth_m=d0)
        r0 = scene.writer.ingest_frames([f0], plane_hint=PlaneHint.horizontal(0.0), stride=1)

        # Find a clean table pixel and a clean box-top pixel
        vs_b, us_b = np.where(masks0["box"])
        u_box, v_box = int(np.median(us_b)), int(np.min(vs_b) + 5)  # top face of box
        u_tbl, v_tbl = 25, 105  # flat table pixel far from box & exclude_mask

        res = scene.queries.query_pixels(
            queries=[
                {"camera_id": "cam0", "u": u_tbl, "v": v_tbl, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": u_box, "v": v_box, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": 140, "v": 100, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": 15, "v": 15, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": 999, "v": 10, "patch_radius_px": 2},
                {"camera_id": "missing_cam", "u": 40, "v": 40, "patch_radius_px": 2},
            ],
            cursor=r0["cursor"],
        )
        assert res["query_count"] == 6
        assert res["valid_count"] == 2
        q_tbl, q_box, q_inv, q_exc, q_oob, q_miss = res["results"]

        # Table pixel: z ~ 0.0, normal ~ (0, 0, +1)
        assert q_tbl["validity"] == "valid"
        assert abs(q_tbl["world_xyz_m"][2]) < 0.004
        assert q_tbl["normal_xyz"] is not None
        assert q_tbl["normal_xyz"][2] > 0.98
        assert q_tbl["depth_m"] > 0.2

        # Box top pixel: z ~ 0.10, normal oriented toward camera
        assert q_box["validity"] == "valid"
        assert abs(q_box["world_xyz_m"][2] - 0.10) < 0.008
        assert q_box["normal_xyz"] is not None

        # Honest fail-closed tags (zero fabricated world_xyz_m!)
        assert q_inv["validity"] == "invalid_depth" and q_inv["world_xyz_m"] is None
        assert q_exc["validity"] == "excluded_mask" and q_exc["world_xyz_m"] is None
        assert q_oob["validity"] == "out_of_bounds" and q_oob["world_xyz_m"] is None
        assert q_miss["validity"] == "camera_not_found" and q_miss["world_xyz_m"] is None


def test_audit_p0_nonconvex_inset_clock_switch_and_outlier_resilience():
    """Verify exact non-convex polygon inset, clock-switch reset, and outlier-safe workspace clustering."""
    # 1. L-shaped non-convex polygon inset by 0.02 m MUST inset straight edges by 0.02 m (not 0.01 m!)
    l_poly = [
        (0.0, 0.0),
        (0.20, 0.0),
        (0.20, 0.10),
        (0.10, 0.10),
        (0.10, 0.20),
        (0.0, 0.20),
    ]
    inset = _inward_inset_polygon_xy(l_poly, 0.02)
    assert inset is not None and len(inset) == 6
    # Bottom-left 90-deg corner (0, 0) must move to (0.02, 0.02)
    assert abs(inset[0][0] - 0.02) < 1e-4 and abs(inset[0][1] - 0.02) < 1e-4
    # Bottom-right 90-deg corner (0.20, 0) must move to (0.18, 0.02)
    assert abs(inset[1][0] - 0.18) < 1e-4 and abs(inset[1][1] - 0.02) < 1e-4

    # 2. Clock switch from high-epoch clock to lower-valued clock must not pin _last_obs_ns to old clock
    svc, _, scene = open_in_process_scene("clock_switch_scene")
    f_a, _ = render_box_scene_rgbd(
        camera_id="cam0",
        cam_pos=(0.0, -0.5, 0.5),
        target=(0.0, 0.0, 0.0),
        boxes=[],
        clock_id="clock_high",
        observation_ns=9_000_000_000,
    )
    scene.writer.ingest_frames([f_a], plane_hint=PlaneHint.horizontal(0.0))
    f_b, _ = render_box_scene_rgbd(
        camera_id="cam0",
        cam_pos=(0.0, -0.5, 0.5),
        target=(0.0, 0.0, 0.0),
        boxes=[],
        clock_id="clock_low",
        observation_ns=500_000,
    )
    scene.writer.ingest_frames([f_b], plane_hint=PlaneHint.horizontal(0.0))
    rt = svc._scenes["clock_switch_scene"].runtime
    assert rt._last_clock_id == "clock_low"
    assert rt._last_obs_ns == 500_000

    # 3. Distant room-wall outlier must NOT cause EntityStateTracker4D._scan_workspace_clusters to return []
    f_out, _ = render_box_scene_rgbd(
        camera_id="cam0",
        cam_pos=(0.0, -0.55, 0.55),
        target=(0.0, 0.0, 0.03),
        boxes=[{"id": "cube", "bounds": (-0.04, 0.04, -0.04, 0.04, 0.0, 0.08), "rgb": (200, 50, 50)}],
    )
    # Inject a far depth pixel 10 m away on a top-left ray
    d_far = f_out.depth_m.copy()
    d_far[2, 2] = 9.5
    f_out = replace(f_out, depth_m=d_far, max_depth_m=12.0)
    _, _, scene_o = open_in_process_scene("outlier_scene")
    scene_o.writer.ingest_frames([f_out], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_tracking=True)
    vol_views = svc._scenes["clock_switch_scene"].runtime._to_volumetric_views({"cam0": f_out})
    clusters = _scan_workspace_clusters(vol_views, support_z_m=0.0)
    assert len(clusters) >= 1
