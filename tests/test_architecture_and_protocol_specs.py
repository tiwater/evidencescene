"""Architecture guardrails, Layer-0 orthogonal specs, MVCC robot contracts, and whole-arm clearance tests."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import inspect
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tests._scene_helpers import assert_unverified_contact

from evidencescene.affordance import CONTACT_MODES, GraspRejectionTracker, validate_contact_mode
from evidencescene.client import SceneClient, SceneHandle, SceneQueries, SceneViewer, SceneWatcher, SceneWriter
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.protocol import (
    ContactCheck,
    ContainmentCheck,
    CorridorQuery,
    DropSlotQueryParams,
    EffectorSpec,
    EffectorState,
    ForegroundQuery,
    GraspRetentionCheck,
    GripperSpec,
    HoldEntity,
    IngestConfig,
    IngestReceipt,
    LifecycleUpdate,
    LiftEvacuationCheck,
    MatingAlignmentQuery,
    PixelQueryItem,
    PrecisionFeatureQuery,
    PrismaticFixtureSpec,
    ReachCapabilitySpec,
    ReanchorFixtureSpec,
    ReceptacleSpec,
    RegionClearParams,
    RegionMergeParams,
    ReleaseEntity,
    RelocateEntity,
    RelocationCheck,
    RevoluteFixtureSpec,
    RobotSpec,
    RobotState,
    RoiChangeQuery,
    SeparationCheck,
    StabilityCheck,
    SurfaceContinuityCheck,
    SweptPathQuery,
    ToolTipQuery,
    TrackConfig,
    WholeArmTrajectoryQuery,
    parse_clearance_query,
    parse_entity_update,
    parse_fixture_spec,
    parse_precision_query,
    parse_region_memory,
    parse_verification_check,
)
from evidencescene.service import SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.spatial_state import SceneCursor, SceneStore
from evidencescene.volumetric import Capsule3D

from evidencescene.protocol.requests import ContactProposalParams, SceneOpenParams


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


def _render_tabletop_frame(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    width: int = 160,
    height: int = 120,
    fx: float = 150.0,
    fy: float = 150.0,
    table_z: float = 0.0,
    observation_ns: int = 100_000_000,
) -> CalibratedRGBDFrame:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at_opencv(cam_pos, target)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_w = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1) @ T[:3, :3].T
    o = T[:3, 3]

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), (185, 180, 170), dtype=np.uint8)

    dz = dirs_w[:, :, 2]
    hit_p = np.abs(dz) > 1e-7
    tp = np.where(hit_p, (table_z - o[2]) / np.where(hit_p, dz, 1.0), np.inf)
    px = o[0] + np.where(hit_p, tp, 0.0) * dirs_w[:, :, 0]
    py = o[1] + np.where(hit_p, tp, 0.0) * dirs_w[:, :, 1]
    valid_p = hit_p & (tp > 0.05) & (tp < 3.0) & (np.abs(px) <= 0.70) & (np.abs(py) <= 0.60)
    depth = np.where(valid_p, tp, depth)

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
            rgb[hit] = np.asarray(color, dtype=np.uint8)

    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=np.where(np.isfinite(depth), depth, np.nan).astype(np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        sensor_clock_id="clk",
        observation_ns=observation_ns,
    )


def test_protocol_layer0_pure_stdlib_and_roundtrip_all_specs():
    """Verify Layer-0 protocol modules are pure stdlib and every robot/write/query spec round-trips losslessly."""
    proto_dir = Path(__file__).resolve().parents[1] / "evidencescene" / "protocol"
    forbidden = {"numpy", "scipy", "cv2", "torch", "PIL"}
    for fname in ("robot.py", "requests.py", "queries.py", "receipts.py"):
        tree = ast.parse((proto_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden, (fname, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in forbidden, (fname, node.module)
                # L0 purity: a protocol module may only reach other `evidencescene.protocol.*`
                # modules (stdlib-only, so purity is preserved). Reaching any OTHER
                # evidencescene subpackage from L0 is forbidden. Intra-`protocol` cycles are
                # rejected separately by `tools/check_arch.py`, which holds `protocol` in
                # STRICT_INTRA_DAG_PACKAGES.
                if top == "evidencescene":
                    assert node.module.startswith("evidencescene.protocol."), (
                        fname,
                        node.module,
                    )

    # Robot specs
    rspec = RobotSpec(
        robot_id="arm0",
        effectors={
            "default": EffectorSpec(
                tool_capsules_local=({"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.10], "radius_m": 0.025},),
                max_jaw_width_m=0.085,
                open_jaw_span_m=0.080,
                finger_thickness_m=0.015,
                finger_pad_length_m=0.045,
                min_grasp_depth_m=0.012,
                wrist_to_tcp_m=0.125,
                r_vertical_max_m=0.55,
                preferred_reach_range_m=(0.20, 0.65),
                max_approach_tilt_rad=0.40,
                reachable_radius_m=0.72,
                min_reach_radius_m=0.15,
                reachable_xy_bounds_local_m=(-0.5, 0.6, -0.5, 0.5),
            )
        },
    )
    assert RobotSpec.from_payload(rspec.to_payload()) == rspec

    T = ((1.0, 0.0, 0.0, 0.2), (0.0, 1.0, 0.0, -0.1), (0.0, 0.0, 1.0, 0.3), (0.0, 0.0, 0.0, 1.0))
    rstate = RobotState(
        robot_id="arm0",
        base_pose_xyyaw=(0.0, -0.4, 0.25),
        link_capsules_world=({"p0_local_m": [0.0, -0.3, 0.2], "p1_local_m": [0.1, -0.2, 0.3], "radius_m": 0.04},),
        effectors={"default": EffectorState(pose_se3=T, jaw_width_m=0.06, held_entity_id="mug_1")},
        timestamp_ns=12345,
        clock_id="robot-clk",
    )
    assert RobotState.from_payload(rstate.to_payload()) == rstate
    assert rstate.held_entity_ids == ("mug_1",)
    assert rstate.effector("default").position_xyz_m == (0.2, -0.1, 0.3)

    gspec = GripperSpec(max_jaw_width_m=0.08, open_jaw_span_m=0.075, wrist_to_tcp_m=0.13)
    assert GripperSpec.from_payload(gspec.to_payload()) == gspec
    assert not hasattr(gspec, "keep_upright") and not hasattr(gspec, "max_tilt_rad")

    reach = ReachCapabilitySpec(
        base_xy_m=(0.0, -0.35),
        r_vertical_max_m=0.52,
        preferred_reach_range_m=(0.15, 0.58),
        max_approach_tilt_rad=0.42,
        open_jaw_span_m=0.078,
        finger_pad_length_m=0.045,
        wrist_to_tcp_m=0.130,
    )
    assert ReachCapabilitySpec.from_payload(reach.to_payload()) == reach

    # Write & entity transition specs
    icfg = IngestConfig(stride=2, enable_tracking=True, far_plane_is_free_space=True)
    assert IngestConfig.from_payload(icfg.to_payload()) == icfg
    tcfg = TrackConfig(fast=True, roi_radius_m=0.22)
    assert tcfg.effective_detect_intruders is False
    assert TrackConfig.from_payload(tcfg.to_payload()).fast is True

    for ent_upd in (
        HoldEntity(robot_id="arm0", effector_id="default", effector_pose_se3=T),
        ReleaseEntity(robot_id="arm0", effector_id="default", release_xyz_m=(0.1, 0.2, 0.05), settling=True),
        RelocateEntity(world_xyz_m=(0.1, 0.2, 0.3), region_id="tray", whole_cavity_verify=True),
        LifecycleUpdate(world_xyz_m=(0.1, 0.2, 0.3), state="in_fov_verified", reason="test"),
    ):
        assert parse_entity_update(ent_upd.to_payload()) == ent_upd

    for reg_op in (
        RegionMergeParams(region_id="drawer_1", replace=True, max_age_revisions=12, plane_z_m=0.72),
        RegionClearParams(region_id="drawer_1"),
    ):
        assert parse_region_memory(reg_op.to_payload()) == reg_op

    for fix in (
        PrismaticFixtureSpec("drawer_1", "cam0", (120, 90), (0.0, -1.0)),
        RevoluteFixtureSpec("door_1", "cam0", (140, 100), (0.2, 0.3, 0.5), hinge_axis="z"),
        ReanchorFixtureSpec("door_1", hinge_xyz_m=(0.2, 0.4, 0.8), panel_pixel_uv=(320, 240), preserve_baseline_state=False),
    ):
        assert parse_fixture_spec(fix.to_payload()) == fix

    rec = ReceptacleSpec(receptacle_id="tray", mode="surface", bounds_xy_m=(-0.2, 0.2, -0.1, 0.1))
    assert ReceptacleSpec.from_payload(rec.to_payload()) == rec
    px = PixelQueryItem(camera_id="cam0", u=12.0, v=34.0, patch_radius_px=3)
    assert PixelQueryItem.from_payload(px.to_payload()) == px
    roi_q = RoiChangeQuery(center_xyz_m=(0.0, 0.1, 0.05), radius_m=0.04, camera_ids=("cam0",))
    assert RoiChangeQuery.from_payload(roi_q.to_payload()) == roi_q
    drop = DropSlotQueryParams(
        region_id="bin_a",
        item_footprint_xy_m=(0.06, 0.08),
        item_entity_id="mug_1",
        max_slots=6,
        packing_mode="tight",
        reachable_xy_bounds_m=(-0.4, 0.4, -0.4, 0.4),
        reachable_circles_xy_m=({"center_xy_m": [0.0, -0.3], "max_radius_m": 0.65, "min_radius_m": 0.15},),
    )
    assert DropSlotQueryParams.from_payload(drop.to_payload()) == drop

    # Algebraic query unions: Clearance, Verification, Precision
    for cq in (
        SweptPathQuery(waypoints=([0.0, 0.0, 0.1], [0.1, 0.0, 0.1]), step_m=0.012, unknown_policy="allow_unknown_with_ratio"),
        CorridorQuery(start_xyz_m=(0.0, 0.0, 0.2), target_xyz_m=(0.0, 0.0, 0.05), corridor_radius_m=0.03),
        ToolTipQuery(tool_center_xyz_m=(0.0, 0.0, 0.05), jaw_span_m=0.06),
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                ({"p0_local_m": [0.0, 0.0, 0.1], "p1_local_m": [0.0, 0.0, 0.2], "radius_m": 0.03},),
                ({"p0_local_m": [0.1, 0.0, 0.1], "p1_local_m": [0.1, 0.0, 0.2], "radius_m": 0.03},),
            )
        ),
    ):
        assert parse_clearance_query(cq.to_payload()) == cq

    for vc in (
        ContactCheck(contact={"contact_point_xyz_m": [0.0, 0.0, 0.05], "post_stop_state": "sustained_preload"}),
        RelocationCheck(entity_id="mug", region_id="tray", min_added_volume_cm3=4.0),
        StabilityCheck(region_id="tray", displacement_threshold_m=0.015),
        ContainmentCheck(entity_id="mug", region_id="tray", require_post_baseline=True),
        GraspRetentionCheck(entity_id="mug", reference_pose_xyz_m=(0.0, 0.0, 0.2)),
        SeparationCheck(entity_id="mug", region_id="tray"),
        LiftEvacuationCheck(reference_point_xyz_m=(0.0, 0.0, 0.05)),
        SurfaceContinuityCheck(entity_id="mug"),
    ):
        assert parse_verification_check(vc.to_payload()) == vc

    for pq in (
        ForegroundQuery(roi_center_xyz_m=(0.0, 0.0, 0.05), radius_m=0.03),
        PrecisionFeatureQuery(roi_center_xyz_m=(0.0, 0.0, 0.05), radius_m=0.03, expected_kind="thin_rod"),
        MatingAlignmentQuery(
            male_pose_or_feature={"tip_xyz_m": [0.0, 0.0, 0.1]},
            female_feature_or_roi={"roi_center_xyz_m": [0.0, 0.0, 0.08], "radius_m": 0.03},
        ),
    ):
        assert parse_precision_query(pq.to_payload()) == pq


def test_two_level_snapshot_cursor_pointers():
    """Verify SpatialSnapshot tracks cursor_kind and O(1) last_full_observation_cursor."""
    store = SceneStore("two-level-cursor-scene")
    snap0 = store.snapshot()
    assert snap0.cursor_kind == "full_observation"
    assert snap0.last_full_observation_cursor is None

    snap_full = store.commit_bundle(
        snap0.cursor,
        entity_states_3d={"mug_1": {"entity_id": "mug_1"}},
        cause="observation",
        cursor_kind="full_observation",
        last_full_observation_cursor=SceneCursor(snap0.cursor.scene_id, snap0.cursor.epoch, snap0.cursor.revision + 1),
    )
    assert snap_full.cursor_kind == "full_observation"
    assert snap_full.last_full_observation_cursor == snap_full.cursor

    snap_eph = store.commit_bundle(
        snap_full.cursor,
        entity_states_3d={"mug_1": {"entity_id": "mug_1", "step": 1}},
        cause="physical_motion",
        cursor_kind="ephemeral_substep",
    )
    assert snap_eph.cursor_kind == "ephemeral_substep"
    assert snap_eph.last_full_observation_cursor == snap_full.cursor
    assert store.snapshot_at(snap_eph.cursor) == snap_eph


def test_grasp_rejection_tracker_metrics():
    """Verify GraspRejectionTracker records structured counts per physical rejection category."""
    rej = GraspRejectionTracker()
    rej.record("jaw_width")
    rej.record("reach_envelope", 3)
    rej.record("neighbor_collision", 2)
    rej.record("support_collision", 0)
    assert rej.to_metrics() == {
        "rejected_jaw_width": 1,
        "rejected_reach_envelope": 3,
        "rejected_support_collision": 0,
        "rejected_neighbor_collision": 2,
        "rejected_approach_blocked": 0,
        "rejected_forbidden_part": 0,
    }


def test_check_arch_script_enforces_inter_intra_dag_and_sizes():
    """Verify tools/check_arch.py exits 0 with inter-package DAG, intra-package DAG, and size ceilings."""
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "check_arch.py"), "--report-sizes"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"check_arch failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "strict inter+intra DAG, zero cycles" in proc.stdout


def test_spatial_runtime_facade_backwards_compat_reexports():
    """Verify evidencescene.spatial_runtime retains backwards-compatible façade re-exports."""
    from evidencescene.spatial_runtime import (
        CalibratedRGBDFrame as RtFrame,
        CalibratedViewAdapter,
        Capsule3D as RtCapsule3D,
        EntityMaskHint2D,
        EntityObservationHint,
        EvidenceSceneRuntime,
        OrientedBox3D,
        PlaneHint as RtPlaneHint,
        RGBDFrameInput,
        SceneCursor as RtCursor,
        SceneStore as RtStore,
        SweptCollisionVerdict,
        VolumetricClearanceField,
    )
    from evidencescene.volumetric import Capsule3D as VolCapsule3D
    from evidencescene.volumetric import EntityMaskHint2D as VolEntityMaskHint2D

    assert EntityMaskHint2D is VolEntityMaskHint2D
    assert RtCapsule3D is VolCapsule3D
    assert all(
        sym is not None
        for sym in (
            RtFrame,
            CalibratedViewAdapter,
            EntityObservationHint,
            EvidenceSceneRuntime,
            OrientedBox3D,
            RtPlaneHint,
            RGBDFrameInput,
            RtCursor,
            RtStore,
            SweptCollisionVerdict,
            VolumetricClearanceField,
        )
    )


def test_v013_orthogonal_closed_surface_and_zero_var_keyword():
    """Verify exact closed method sets (6+10+12+6+3), ZERO **options escape hatches, and frozen Receipts."""
    from evidencescene.protocol.receipts import __all__ as receipt_names

    def _public_methods(cls: type) -> set[str]:
        return {
            name
            for name, val in cls.__dict__.items()
            if not name.startswith("_") and callable(val)
        }

    assert _public_methods(SceneHandle) == {
        "info",
        "reset",
        "close",
        "pin_cursor",
        "unpin_cursor",
        "pinned_cursors",
    }
    assert _public_methods(SceneWriter) == {
        "upsert_robot",
        "update_robot",
        "ingest_frames",
        "track_step",
        "update_region_memory",
        "bind_entity",
        "update_entity",
        "upsert_receptacle",
        "upsert_fixture",
        "select_surface_target",
    }
    assert _public_methods(SceneQueries) == {
        "snapshot",
        "entities",
        "query_pixels",
        "observe_roi",
        "align_vo_frame",
        "changes",
        "check_clearance",
        "propose_contacts",
        "propose_drop_slots",
        "query_articulation",
        "verify",
        "measure_precision",
    }
    assert _public_methods(SceneViewer) == {
        "surfels",
        "surface_target_view",
        "views_metadata",
        "project_active_entities",
    }
    assert _public_methods(SceneWatcher) == {
        "changes_since",
        "wait_for_changes",
        "watch",
    }

    # ZERO **options (VAR_KEYWORD) escape hatches anywhere on the public client planes!
    for cls in (SceneHandle, SceneWriter, SceneQueries, SceneViewer, SceneWatcher):
        for name in _public_methods(cls):
            sig = inspect.signature(getattr(cls, name))
            for pname, param in sig.parameters.items():
                assert param.kind != inspect.Parameter.VAR_KEYWORD, f"{cls.__name__}.{name} has **{pname} escape hatch!"

    # Pure frozen Receipt dataclasses with .to_dict(), canonical cursor & status, NO dict subscript
    cur = SceneCursor(scene_id="s1", epoch=1, revision=3)
    ing = IngestReceipt(cursor=cur, status="ok", support_plane_z_m=0.75)
    assert ing.cursor == cur and ing.status == "ok"
    d = ing.to_dict()
    assert "cursor" in d and "scene_cursor" not in d and "decision" not in d
    assert IngestReceipt.from_dict(d) == ing
    with pytest.raises(FrozenInstanceError):
        ing.status = "mutated"  # type: ignore[misc]
    with pytest.raises(TypeError):
        _ = ing["status"]  # type: ignore[index]
    assert len(receipt_names) == 18

    # Pure geometric contact modes reject NLP/task verbs
    assert CONTACT_MODES == frozenset({"auto", "antipodal", "rim_pinch", "handle_wrap", "normal_press", "planar_push"})
    for mode in CONTACT_MODES:
        assert validate_contact_mode(mode) == mode
    for bad_verb in ("pour", "transport_liquid", "mug_handle", "cup_handle", "pull_drawer", "push_button", "grasp"):
        with pytest.raises(ValueError):
            validate_contact_mode(bad_verb)


def test_first_class_robot_mvcc_time_travel_and_bidirectional_held_sync():
    """Verify MVCC RobotSpec/RobotState time-travel, reset persistence, and zero split-brain held sync."""
    robot_spec = RobotSpec(
        robot_id="arm0",
        effectors={
            "default": EffectorSpec(
                tool_capsules_local=(Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.08), radius_m=0.02),),
                max_jaw_width_m=0.085,
                reachable_radius_m=0.75,
            )
        },
    )
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("robot_mvcc", SceneOpenParams(robot=robot_spec))

    # RobotSpec committed at open_scene and reflected in SnapshotReceipt
    snap0 = scene.queries.snapshot()
    assert "arm0" in snap0.robot_specs
    assert snap0.robot_specs["arm0"]["effectors"]["default"]["max_jaw_width_m"] == pytest.approx(0.085)

    # Atomic frame-synced robot_state commit on ingest_frames
    cam_l = _render_tabletop_frame("cam_l", cam_pos=(-0.45, -0.45, 0.60), target=(0.0, 0.0, 0.04), boxes=[((-0.03, 0.03, -0.03, 0.03, 0.0, 0.08), (210, 60, 50))])
    cam_r = _render_tabletop_frame("cam_r", cam_pos=(0.45, -0.45, 0.60), target=(0.0, 0.0, 0.04), boxes=[((-0.03, 0.03, -0.03, 0.03, 0.0, 0.08), (210, 60, 50))])
    T_a = np.eye(4, dtype=np.float64)
    T_a[:3, 3] = [0.0, 0.0, 0.12]
    rs_1 = RobotState(
        robot_id="arm0",
        base_pose_xyyaw=(0.0, -0.45, 0.0),
        link_capsules_world=(Capsule3D((0.0, -0.40, 0.20), (0.0, -0.25, 0.25), radius_m=0.035),),
        effectors={"default": EffectorState(pose_se3=T_a, jaw_width_m=0.08)},
    )
    ing = scene.writer.ingest_frames([cam_l, cam_r], robot_state=rs_1, plane_hint=PlaneHint.horizontal(0.0))
    cur_1 = ing.cursor
    snap_1 = scene.queries.snapshot(at_cursor=cur_1)
    assert snap_1.robot_states["arm0"]["base_pose_xyyaw"] == [0.0, -0.45, 0.0]
    assert len(snap_1.robot_states["arm0"]["link_capsules_world"]) == 1

    # Direction 1: update_robot(held_entity_id="mug_a") -> syncs entity_lifecycles["mug_a"] == "held_by_effector"
    T_b = np.eye(4, dtype=np.float64)
    T_b[:3, 3] = [0.0, 0.0, 0.06]
    r_hold = scene.writer.update_robot(
        RobotState(
            robot_id="arm0",
            link_capsules_world=(Capsule3D((0.0, -0.35, 0.28), (0.0, -0.15, 0.32), radius_m=0.035),),
            effectors={"default": EffectorState(pose_se3=T_b, jaw_width_m=0.04, held_entity_id="mug_a")},
        )
    )
    snap_2 = scene.queries.snapshot()
    assert snap_2.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] == "mug_a"
    assert snap_2.entity_lifecycles["mug_a"]["state"] == "held_by_effector"

    # MVCC time-travel: historical snapshot at cur_1 still sees T_a and old capsules (zero mutable skew!)
    snap_1_again = scene.queries.snapshot(at_cursor=cur_1)
    assert snap_1_again.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] is None
    assert snap_1_again.robot_states["arm0"]["effectors"]["default"]["pose_se3"][2][3] == pytest.approx(0.12)
    assert snap_2.robot_states["arm0"]["effectors"]["default"]["pose_se3"][2][3] == pytest.approx(0.06)

    # Direction 2: update_entity(ReleaseEntity) -> clears RobotState.effectors["default"].held_entity_id
    scene.writer.update_entity("mug_a", ReleaseEntity(robot_id="arm0", effector_id="default"))
    snap_3 = scene.queries.snapshot()
    assert snap_3.entity_lifecycles["mug_a"]["state"] == "post_release_settling"
    assert snap_3.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] is None

    # Direction 3: update_entity(HoldEntity) -> sets RobotState.effectors["default"].held_entity_id
    scene.writer.update_entity("mug_b", HoldEntity(robot_id="arm0", effector_id="default", effector_pose_se3=T_b))
    snap_4 = scene.queries.snapshot()
    assert snap_4.entity_lifecycles["mug_b"]["state"] == "held_by_effector"
    assert snap_4.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] == "mug_b"

    # Direction 4: update_robot(held_entity_id=None) -> transitions mug_b out of held_by_effector
    scene.writer.update_robot(
        RobotState(
            robot_id="arm0",
            effectors={"default": EffectorState(pose_se3=T_a, jaw_width_m=0.08, held_entity_id=None)},
        )
    )
    snap_5 = scene.queries.snapshot()
    assert snap_5.entity_lifecycles["mug_b"]["state"] == "post_release_settling"
    assert snap_5.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] is None

    # Epoch reset preserves static RobotSpec while clearing dynamic RobotState!
    scene.reset(reason="base_relocated")
    snap_reset = scene.queries.snapshot()
    assert "arm0" in snap_reset.robot_specs
    assert snap_reset.robot_states == {}
    assert r_hold.subject_id == "arm0"


def test_first_class_robot_1arg_clearance_whole_arm_and_1arg_drop_slots():
    """Verify 1-arg check_clearance(waypoints), WholeArmTrajectoryQuery, 1-2 arg drop slots, and query-level keep_upright."""
    robot = RobotSpec(
        robot_id="default",
        effectors={
            "default": EffectorSpec(
                tool_capsules_local=(Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.06), radius_m=0.018),),
                max_jaw_width_m=0.090,
                open_jaw_span_m=0.085,
                reachable_radius_m=0.80,
            )
        },
    )
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("robot_ergonomics", SceneOpenParams(robot=robot))

    # Scene: tall obstacle wall at x in [-0.03, 0.03], y in [-0.04, 0.04], z in [0.0, 0.16],
    # plus a graspable mug at x = -0.18, y = 0.0, z in [0.0, 0.08]
    boxes = [
        ((-0.03, 0.03, -0.04, 0.04, 0.0, 0.16), (200, 60, 50)),
        ((-0.21, -0.15, -0.03, 0.03, 0.0, 0.08), (50, 140, 210)),
    ]
    cam_l = _render_tabletop_frame("cam_l", cam_pos=(-0.45, -0.50, 0.65), target=(0.0, 0.0, 0.06), boxes=boxes)
    cam_r = _render_tabletop_frame("cam_r", cam_pos=(0.45, -0.50, 0.65), target=(0.0, 0.0, 0.06), boxes=boxes)

    scene.writer.ingest_frames(
        [cam_l, cam_r],
        robot_state=RobotState(base_pose_xyyaw=(0.0, -0.42, 0.0)),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    # 1. 1-arg check_clearance(waypoints) auto-resolves tool_capsules_local from RobotSpec!
    clr_free = scene.queries.check_clearance([(-0.20, -0.16, 0.12), (0.20, -0.16, 0.12)])
    assert clr_free.status == "clear", clr_free
    clr_hit = scene.queries.check_clearance([(-0.16, 0.0, 0.08), (0.16, 0.0, 0.08)])
    assert clr_hit.status == "blocked", clr_hit
    assert clr_hit.first_blocking_xyz_m is not None

    # 2. WholeArmTrajectoryQuery: clear overhead arc vs colliding forearm sweep
    arm_clear = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (
                    Capsule3D((-0.20, -0.25, 0.22), (-0.20, -0.16, 0.16), radius_m=0.020),
                    Capsule3D((-0.20, -0.16, 0.16), (-0.20, -0.16, 0.10), radius_m=0.016),
                ),
                (
                    Capsule3D((0.20, -0.25, 0.22), (0.20, -0.16, 0.16), radius_m=0.020),
                    Capsule3D((0.20, -0.16, 0.16), (0.20, -0.16, 0.10), radius_m=0.016),
                ),
            )
        )
    )
    assert arm_clear.status == "clear", arm_clear
    assert arm_clear.metrics.get("query_kind") == "whole_arm"

    arm_blocked = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (Capsule3D((-0.18, 0.0, 0.12), (-0.12, 0.0, 0.08), radius_m=0.020),),
                (Capsule3D((0.12, 0.0, 0.12), (0.18, 0.0, 0.08), radius_m=0.020),),
            )
        )
    )
    assert arm_blocked.status == "blocked", arm_blocked
    assert arm_blocked.first_blocking_segment == 0
    assert arm_blocked.first_blocking_xyz_m is not None

    # 3. 1-2 arg propose_drop_slots("tray", item=...) + auto-held entity resolution!
    scene.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="tray",
            mode="surface",
            bounds_xy_m=(0.08, 0.28, -0.22, -0.04),
            floor_z_m=0.0,
            rim_z_m=0.0,
        )
    )
    slots_2arg = scene.queries.propose_drop_slots("tray", item=(0.05, 0.05))
    assert slots_2arg.status == "ok" and len(slots_2arg.slots) >= 1, slots_2arg

    # Pick mug entity and hold it -> 1-arg propose_drop_slots("tray") auto-resolves held item!
    ents = scene.queries.entities()
    mug_eid = min(
        ents.entity_states_3d.keys(),
        key=lambda k: abs(float(ents.entity_states_3d[k]["obb"]["center_xyz_m"][0]) - (-0.18)),
    )
    contacts = scene.queries.propose_contacts(mug_eid, ContactProposalParams(keep_upright=True, max_tilt_rad=0.35, max_candidates=4))
    assert_unverified_contact(contacts)
    assert 1 <= len(contacts.candidates) <= 4

    scene.writer.update_entity(mug_eid, HoldEntity())
    slots_1arg = scene.queries.propose_drop_slots("tray")
    assert slots_1arg.status == "ok" and len(slots_1arg.slots) >= 1, slots_1arg


def test_v013_review_hardening_robot_merge_snapshot_immutability_and_entities_mvcc():
    """Regression suite for v0.13.0 code review findings #1, #2, #3, #4, #6."""
    import http.client
    from types import MappingProxyType
    from evidencescene.protocol.receipts import SnapshotReceipt
    from evidencescene.protocol.robot import UNSET
    from evidencescene.protocol.types import PROTOCOL_VERSION, json_sanitize
    from evidencescene.service.http_server import SceneHTTPServer

    assert PROTOCOL_VERSION == "es.service.v2"

    # Finding #1 (P0): EffectorState(pose_se3=T) omits held_entity_id (UNSET) -> preserves held binding!
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, 3] = [0.0, 0.0, 0.10]
    T1 = np.eye(4, dtype=np.float64)
    T1[:3, 3] = [0.05, 0.02, 0.18]
    eff_stream = EffectorState(pose_se3=T1)
    assert eff_stream.held_entity_id is UNSET
    assert "held_entity_id" not in eff_stream.to_payload()
    assert EffectorState.from_payload(eff_stream.to_payload()).held_entity_id is UNSET

    eff_clear = EffectorState(pose_se3=T1, held_entity_id=None)
    assert eff_clear.held_entity_id is None
    assert "held_entity_id" in eff_clear.to_payload()
    assert eff_clear.to_payload()["held_entity_id"] is None
    assert EffectorState.from_payload(eff_clear.to_payload()).held_entity_id is None

    # Test end-to-end over real HTTP v2 server so JSON wire round-trip preserves UNSET vs None!
    svc = SceneService()
    server = SceneHTTPServer(svc, host="127.0.0.1", port=0)
    server.start_background()
    try:
        # Finding #4: /v1 routes fail loudly at handshake; mismatched protocol header fails fast
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        try:
            conn.request("GET", "/v1/health", headers={"X-EvidenceScene-Protocol": PROTOCOL_VERSION})
            resp_v1 = conn.getresponse()
            body_v1 = resp_v1.read().decode("utf-8")
            assert resp_v1.status == 404
            assert "es.service.v2" in body_v1

            conn.request("GET", "/v2/health", headers={"X-EvidenceScene-Protocol": "es.service.v1"})
            resp_mismatch = conn.getresponse()
            body_mm = resp_mismatch.read().decode("utf-8")
            assert resp_mismatch.status == 400
            assert "Protocol version mismatch" in body_mm
        finally:
            conn.close()

        client = SceneClient.connect(server.url, use_shm=False)
        try:
            robot = RobotSpec(robot_id="arm0", effectors={"default": EffectorSpec(max_jaw_width_m=0.085)})
            # Finding #6: RobotSpec / RobotState deep-frozen via MappingProxyType
            assert isinstance(robot.effectors, MappingProxyType)
            with pytest.raises(TypeError):
                robot.effectors["other"] = EffectorSpec()  # type: ignore[index]
            assert json_sanitize(robot)["robot_id"] == "arm0"

            scene = client.open_scene("review_hardening", SceneOpenParams(robot=robot))
            cap = Capsule3D((0.0, -0.35, 0.20), (0.0, -0.20, 0.25), radius_m=0.03)
            cam_l = _render_tabletop_frame(
                "cam_l",
                cam_pos=(-0.45, -0.45, 0.60),
                target=(0.0, 0.0, 0.04),
                boxes=[((-0.03, 0.03, -0.03, 0.03, 0.0, 0.08), (210, 60, 50))],
            )
            cam_r = _render_tabletop_frame(
                "cam_r",
                cam_pos=(0.45, -0.45, 0.60),
                target=(0.0, 0.0, 0.04),
                boxes=[((-0.03, 0.03, -0.03, 0.03, 0.0, 0.08), (210, 60, 50))],
            )
            scene.writer.ingest_frames(
                [cam_l, cam_r],
                robot_state=RobotState(
                    robot_id="arm0",
                    base_pose_xyyaw=(0.0, -0.45, 0.0),
                    link_capsules_world=(cap,),
                    effectors={"default": EffectorState(pose_se3=T0, jaw_width_m=0.04, held_entity_id="mug_1")},
                ),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            # High-rate pose streaming WITHOUT re-passing held_entity_id or link_capsules_world
            scene.writer.update_robot(
                RobotState(
                    robot_id="arm0",
                    effectors={"default": EffectorState(pose_se3=T1)},
                )
            )
            snap_stream = scene.queries.snapshot()
            assert snap_stream.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] == "mug_1"
            assert snap_stream.entity_lifecycles["mug_1"]["state"] == "held_by_effector"
            assert snap_stream.entity_lifecycles["mug_1"]["world_xyz_m"] == pytest.approx([0.05, 0.02, 0.18])
            assert len(snap_stream.robot_states["arm0"]["link_capsules_world"]) == 1

            # Explicit link_capsules_world=() clears capsules EVEN when base_pose_xyyaw is also updated
            scene.writer.update_robot(
                RobotState(
                    robot_id="arm0",
                    base_pose_xyyaw=(0.1, -0.45, 0.0),
                    link_capsules_world=(),
                )
            )
            snap_clear_caps = scene.queries.snapshot()
            assert snap_clear_caps.robot_states["arm0"]["link_capsules_world"] == []
            assert snap_clear_caps.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] == "mug_1"

            # Finding #2: entities(states=["held_by_effector"], include_lifecycles=False) must NOT return empty!
            ents_filtered = scene.queries.entities(states=["held_by_effector"], include_lifecycles=False)
            assert "mug_1" in ents_filtered.entities
            assert ents_filtered.entity_lifecycles == {}
            assert ents_filtered.entities["mug_1"]["lifecycle"] is None

            # Explicit held_entity_id=None DOES release cleanly
            scene.writer.update_robot(
                RobotState(
                    robot_id="arm0",
                    effectors={"default": EffectorState(pose_se3=T1, held_entity_id=None)},
                )
            )
            snap_rel = scene.queries.snapshot()
            assert snap_rel.robot_states["arm0"]["effectors"]["default"]["held_entity_id"] is None
            assert snap_rel.entity_lifecycles["mug_1"]["state"] == "post_release_settling"

            # Finding #3: SnapshotReceipt.data does NOT duplicate promoted fields (1x payload) & round-trips cleanly
            for promoted in (
                "entity_states_3d",
                "entity_lifecycles",
                "robot_specs",
                "robot_states",
                "relation_edges",
                "cameras_used",
            ):
                assert promoted not in snap_rel.data
            rt_snap = SnapshotReceipt.from_dict(snap_rel.to_dict())
            assert rt_snap == snap_rel
            assert "robot_states" not in rt_snap.data

            # Finding #6: Frozen Receipts wrap nested mappings in read-only MappingProxyType
            assert isinstance(snap_rel.data, MappingProxyType)
            assert isinstance(snap_rel.robot_states, MappingProxyType)
            with pytest.raises(TypeError):
                snap_rel.data["injected"] = 1  # type: ignore[index]
            with pytest.raises(TypeError):
                snap_rel.robot_states["arm0"]["robot_id"] = "hacked"  # type: ignore[index]
        finally:
            client.close()
    finally:
        server.stop()


def test_whole_arm_trajectory_validation_held_obb_and_chord_cutting_guard():
    """Regression suite for Finding #5: WholeArmTrajectoryQuery validation, held_obb sweep, and rotation bound."""
    import math
    from evidencescene.volumetric import OrientedBox3D

    # 1. Mismatched capsule counts across frames fail fast with ValueError
    with pytest.raises(ValueError, match="expected 2"):
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (
                    Capsule3D((0.0, 0.0, 0.2), (0.0, 0.0, 0.1), radius_m=0.02),
                    Capsule3D((0.0, 0.0, 0.1), (0.0, 0.0, 0.05), radius_m=0.015),
                ),
                (Capsule3D((0.1, 0.0, 0.2), (0.1, 0.0, 0.1), radius_m=0.02),),
            )
        )

    # 2. held_obb without effector_poses_world fails fast
    with pytest.raises(ValueError, match="effector_poses_world"):
        WholeArmTrajectoryQuery(
            link_capsule_frames=((Capsule3D((0.0, 0.0, 0.2), (0.0, 0.0, 0.1), radius_m=0.02),),),
            held_obb="mug_1",
        )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("whole_arm_hardening")
    # Scene with a central obstacle wall at x in [-0.03, 0.03], y in [-0.04, 0.04], z in [0.0, 0.14],
    # and a mug at x = -0.18, y = 0.0, z in [0.0, 0.08]
    boxes = [
        ((-0.03, 0.03, -0.04, 0.04, 0.0, 0.14), (200, 60, 50)),
        ((-0.21, -0.15, -0.03, 0.03, 0.0, 0.08), (50, 140, 210)),
    ]
    cam_l = _render_tabletop_frame("cam_l", cam_pos=(-0.45, -0.50, 0.65), target=(0.0, 0.0, 0.06), boxes=boxes)
    cam_r = _render_tabletop_frame("cam_r", cam_pos=(0.45, -0.50, 0.65), target=(0.0, 0.0, 0.06), boxes=boxes)
    scene.writer.ingest_frames([cam_l, cam_r], plane_hint=PlaneHint.horizontal(0.0))

    ents = scene.queries.entities()
    mug_eid = min(
        ents.entity_states_3d.keys(),
        key=lambda k: abs(float(ents.entity_states_3d[k]["obb"]["center_xyz_m"][0]) - (-0.18)),
    )
    scene.writer.update_entity(mug_eid, HoldEntity())

    from tests._scene_helpers import publish_verified_payload
    publish_verified_payload(svc, scene, mug_eid)
    # 3. Auto-excluding held mug prevents wrist capsule at mug's initial location from false self-collision!
    wrist_clear_of_wall = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (Capsule3D((-0.18, 0.0, 0.16), (-0.18, 0.0, 0.05), radius_m=0.018),),
                (Capsule3D((-0.18, -0.15, 0.16), (-0.18, -0.15, 0.05), radius_m=0.018),),
            )
        )
    )
    # Removing only the owned points leaves unseen space behind the object.
    assert wrist_clear_of_wall.status == "unknown", wrist_clear_of_wall
    assert wrist_clear_of_wall.unknown_cause == "foreground_occlusion"
    assert wrist_clear_of_wall.metrics["excluded_held_voxel_count"] > 0
    assert mug_eid in wrist_clear_of_wall.metrics.get("excluded_held_entity_ids", [])

    # 4. Arm capsules clear OVER the obstacle wall (z=0.22..0.19), but carried tall held_obb hangs down
    #    (tool-local center z=-0.09, height=0.12 -> reaches z=0.07) and COLLIDES with wall (z<=0.14)!
    T_start = np.eye(4, dtype=np.float64)
    T_start[:3, 3] = [-0.18, 0.0, 0.19]
    T_end = np.eye(4, dtype=np.float64)
    T_end[:3, 3] = [0.18, 0.0, 0.19]
    high_arm_frames = (
        (Capsule3D((-0.18, 0.0, 0.25), (-0.18, 0.0, 0.19), radius_m=0.018),),
        (Capsule3D((0.18, 0.0, 0.25), (0.18, 0.0, 0.19), radius_m=0.018),),
    )
    # Without held_obb -> high arm is clear
    arm_only = scene.queries.check_clearance(WholeArmTrajectoryQuery(link_capsule_frames=high_arm_frames))
    assert arm_only.status == "clear", arm_only

    # With carried held_obb hanging below TCP -> BLOCKED by central wall!
    carried_obb = OrientedBox3D(
        center_xyz_m=(0.0, 0.0, -0.09),
        extents_xyz_m=(0.06, 0.06, 0.12),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(0.0, 0.0, 1.0),
        up_alignment_cos=1.0,
    )
    arm_with_held = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=high_arm_frames,
            held_obb=carried_obb,
            held_obb_frame="tool",
            effector_poses_world=(T_start, T_end),
        )
    )
    assert arm_with_held.status == "blocked", arm_with_held
    assert arm_with_held.metrics.get("swept_held_obb") is True

    # 5. Chord-cutting epistemic guard: 90-degree single-step link rotation fails closed to `unknown`
    #    instead of fabricating `clear`, while densifying into 3 steps (45->22.5 deg) certifies `clear`!
    sparse_rot = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (Capsule3D((-0.18, -0.18, 0.22), (-0.18, -0.18, 0.08), radius_m=0.015),),
                (Capsule3D((-0.18, -0.18, 0.22), (-0.04, -0.18, 0.22), radius_m=0.015),),
            )
        )
    )
    assert sparse_rot.status == "unknown", sparse_rot
    assert sparse_rot.reason == "whole_arm_keyframe_rotation_exceeds_chord_bound"
    assert sparse_rot.reobservation_hint is not None
    assert sparse_rot.metrics["max_link_rotation_rad"] > 1.5

    # Densify into 4 keyframes (30 deg per step < 37 deg limit) -> certified `clear`!
    dense_frames = []
    for k in range(4):
        ang = (math.pi / 2.0) * (k / 3.0)
        tip = (-0.18 + 0.14 * math.sin(ang), -0.18, 0.22 - 0.14 * math.cos(ang))
        dense_frames.append((Capsule3D((-0.18, -0.18, 0.22), tip, radius_m=0.015),))
    dense_rot = scene.queries.check_clearance(WholeArmTrajectoryQuery(link_capsule_frames=tuple(dense_frames)))
    assert dense_rot.status == "clear", dense_rot
    assert dense_rot.metrics["max_link_rotation_rad"] < 0.65
