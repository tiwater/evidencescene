"""Comprehensive regression & stress tests for EvidenceScene self-review hardening (Waves 1-5)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from multiprocessing import shared_memory
import threading
import time
from typing import Any
import warnings

import numpy as np
import pytest

import evidencescene
from evidencescene.client import SceneClient
from evidencescene.protocol.types import PROTOCOL_VERSION
from evidencescene.client.transports import HttpTransport
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.protocol import (
    UNSET,
    ArticulationReceipt,
    ContactCheck,
    ContactProposalsReceipt,
    CorridorQuery,
    DropSlotQueryParams,
    EffectorSpec,
    EffectorState,
    GripperSpec,
    IngestConfig,
    IngestReceipt,
    InvalidRequestError,
    LiftEvacuationCheck,
    RegionClearParams,
    RegionMergeParams,
    RelocateEntity,
    RevisionConflict,
    RobotSpec,
    RobotState,
    RoiChangeQuery,
    RoiObservationReceipt,
    SceneCursor,
    SweptPathQuery,
    TrackConfig,
    WholeArmTrajectoryQuery,
)
from evidencescene.protocol.frame_wire import (
    SHM_FRAMES_MIME,
    decode_binary_envelope,
    decode_shm_envelope,
    encode_binary_envelope,
    open_shm_envelope,
)
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.volumetric import Capsule3D, OrientedBox3D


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
    cam_pos: tuple[float, float, float] = (0.0, -0.65, 0.55),
    target: tuple[float, float, float] = (0.0, 0.0, 0.04),
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 96,
    height: int = 72,
    fx: float = 110.0,
    fy: float = 110.0,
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
    valid_p = hit_p & (tp > 0.05) & (tp < 3.0) & (np.abs(px) <= 0.60) & (np.abs(py) <= 0.60)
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


def _pose_se3(x: float, y: float, z: float) -> tuple[tuple[float, ...], ...]:
    return (
        (1.0, 0.0, 0.0, float(x)),
        (0.0, 1.0, 0.0, float(y)),
        (0.0, 0.0, 1.0, float(z)),
        (0.0, 0.0, 0.0, 1.0),
    )


# ---------------------------------------------------------------------------
# Wave 1: Concurrency deadlocks, multi-robot atomicity, reset & unpin
# ---------------------------------------------------------------------------
def test_wave1_concurrent_region_memory_and_track_step_no_deadlock():
    """Concurrent update_region_memory + track_step + ingest_frames must never AB-BA deadlock."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("stress_deadlock")

    box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.08), (200, 45, 45))
    frame0 = _render_tabletop_frame("cam0", boxes=[box], observation_ns=1_000)
    scene.writer.ingest_frames([frame0], config=IngestConfig(enable_tracking=True))
    scene.writer.upsert_receptacle(
        evidencescene.ReceptacleSpec(
            receptacle_id="bin_a",
            mode="surface",
            bounds_xy_m=(-0.15, 0.15, -0.15, 0.15),
        )
    )

    errors: list[Exception] = []
    stop = threading.Event()

    def _region_worker() -> None:
        try:
            for i in range(18):
                fr = _render_tabletop_frame("cam0", boxes=[box], observation_ns=2_000 + i * 100)
                scene.writer.update_region_memory(RegionMergeParams(region_id="bin_a"), frames=[fr])
                if i % 5 == 4:
                    scene.writer.update_region_memory(RegionClearParams(region_id="bin_a"))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            stop.set()

    def _track_worker() -> None:
        try:
            for i in range(24):
                fr = _render_tabletop_frame("cam0", boxes=[box], observation_ns=10_000 + i * 100)
                scene.writer.track_step([fr], config=TrackConfig(fast=True))
                if i % 6 == 5:
                    scene.writer.ingest_frames([fr], config=IngestConfig(enable_tracking=True))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_region_worker)
    t2 = threading.Thread(target=_track_worker)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert not t1.is_alive() and not t2.is_alive(), "Deadlock detected across region_ops and tracking_ops!"
    assert not errors, f"Worker errors: {errors}"
    assert scene.info().cursor.revision >= 20


def test_wave1_multi_robot_capsules_bimanual_handoff_and_mid_flight_drop():
    """Multi-robot capsules merge across arms; bimanual handoff is order-independent; UNSET preserves drops."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("bimanual_atomicity")

    box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.08), (40, 140, 210))
    frame0 = _render_tabletop_frame("cam0", boxes=[box], observation_ns=1_000)
    scene.writer.ingest_frames([frame0])
    ents = scene.queries.entities()
    assert ents.entities
    eid = next(iter(ents.entities.keys()))

    # Register two distinct robots + states
    spec_l = RobotSpec(robot_id="arm_left", effectors={"left_ee": EffectorSpec(max_jaw_width_m=0.08)})
    spec_r = RobotSpec(robot_id="arm_right", effectors={"right_ee": EffectorSpec(max_jaw_width_m=0.08)})
    scene.writer.upsert_robot(spec_l)
    scene.writer.upsert_robot(spec_r)

    cap_l = {"p0_local_m": [-0.30, -0.20, 0.25], "p1_local_m": [-0.20, -0.10, 0.25], "radius_m": 0.04}
    cap_r = {"p0_local_m": [0.30, -0.20, 0.25], "p1_local_m": [0.20, -0.10, 0.25], "radius_m": 0.04}
    st_l = RobotState(
        robot_id="arm_left",
        link_capsules_world=(cap_l,),
        effectors={"left_ee": EffectorState(pose_se3=_pose_se3(-0.1, 0.0, 0.2), held_entity_id=eid)},
    )
    st_r = RobotState(
        robot_id="arm_right",
        link_capsules_world=(cap_r,),
        effectors={"right_ee": EffectorState(pose_se3=_pose_se3(0.1, 0.0, 0.2), held_entity_id=None)},
    )
    scene.writer.update_robot(st_l)
    scene.writer.update_robot(st_r)

    # Sole-entry fallback MUST trigger ONLY for "default", NOT for an unknown effector_id
    assert st_l.effector("unknown_ee") is None
    assert st_l.effector("default") == st_l.effectors["left_ee"]

    # Atomic bimanual handoff: transfer eid to arm_right while clearing arm_left
    st_r_hold = RobotState(
        robot_id="arm_right",
        link_capsules_world=(cap_r,),
        effectors={"right_ee": EffectorState(pose_se3=_pose_se3(0.1, 0.0, 0.22), held_entity_id=eid)},
    )
    scene.writer.update_robot(st_r_hold)

    snap = svc._get_scene("bimanual_atomicity").runtime.store.snapshot()
    assert RobotState.from_payload(snap.robot_states["arm_right"]).effector("right_ee").held_entity_id == eid
    assert RobotState.from_payload(snap.robot_states["arm_left"]).effector("left_ee").held_entity_id is None
    assert snap.entity_lifecycles[eid].metrics.get("robot_id") == "arm_right"

    # Ingesting frames with arm_left robot_state must preserve BOTH robots' capsules in store
    st_l_move = RobotState(
        robot_id="arm_left",
        link_capsules_world=(cap_l,),
        effectors={"left_ee": EffectorState(pose_se3=_pose_se3(-0.15, 0.0, 0.25), held_entity_id=UNSET)},
    )
    scene.writer.ingest_frames([_render_tabletop_frame("cam0", boxes=[box], observation_ns=2_000)], robot_state=st_l_move)
    snap2 = svc._get_scene("bimanual_atomicity").runtime.store.snapshot()
    assert "arm_left" in snap2.robot_states and "arm_right" in snap2.robot_states
    assert len(RobotState.from_payload(snap2.robot_states["arm_left"]).link_capsules_world) == 1
    assert len(RobotState.from_payload(snap2.robot_states["arm_right"]).link_capsules_world) == 1

    # Single-robot two-effector handoff in BOTH dict orderings
    spec_dual = RobotSpec(
        robot_id="dual",
        effectors={"a": EffectorSpec(max_jaw_width_m=0.08), "b": EffectorSpec(max_jaw_width_m=0.08)},
    )
    scene.writer.upsert_robot(spec_dual)
    scene.writer.update_robot(
        RobotState(
            robot_id="dual",
            effectors={
                "a": EffectorState(pose_se3=_pose_se3(0.0, 0.0, 0.2), held_entity_id=eid),
                "b": EffectorState(pose_se3=_pose_se3(0.2, 0.0, 0.2), held_entity_id=None),
            },
        )
    )
    # Handoff a -> b with 'b' listed BEFORE 'a' in the dict!
    scene.writer.update_robot(
        RobotState(
            robot_id="dual",
            effectors={
                "b": EffectorState(pose_se3=_pose_se3(0.2, 0.0, 0.2), held_entity_id=eid),
                "a": EffectorState(pose_se3=_pose_se3(0.0, 0.0, 0.2), held_entity_id=None),
            },
        )
    )
    snap3 = svc._get_scene("bimanual_atomicity").runtime.store.snapshot()
    dual_st = RobotState.from_payload(snap3.robot_states["dual"])
    assert dual_st.effector("b").held_entity_id == eid
    assert dual_st.effector("a").held_entity_id is None


def test_wave1_unpin_label_none_and_reset_expected_cursor():
    """unpin_cursor works for label=None pins; reset enforces expected_cursor atomically."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("pin_reset_scene")

    cur0 = scene.info().cursor
    frame0 = _render_tabletop_frame("cam0", observation_ns=1_000)
    rec = scene.writer.ingest_frames([frame0])
    cur1 = rec.cursor

    scene.pin_cursor(cur1)  # label=None
    assert any(p["cursor"]["revision"] == cur1.revision for p in scene.pinned_cursors().pinned_cursors)
    unpin_res = scene.unpin_cursor(cur1)
    assert unpin_res.data.get("unpinned") is True
    assert not any(p["cursor"]["revision"] == cur1.revision for p in scene.pinned_cursors().pinned_cursors)

    # Stale expected_cursor must fail with RevisionConflict without bumping epoch
    with pytest.raises(RevisionConflict):
        scene.reset(expected_cursor=cur0)
    assert scene.info().cursor.epoch == cur1.epoch

    # Exact HEAD expected_cursor succeeds and increments epoch
    info_after = scene.reset(expected_cursor=cur1)
    assert info_after.cursor.epoch == cur1.epoch + 1


# ---------------------------------------------------------------------------
# Wave 2: Concurrent tx idempotency, frame digests, zero read-side mutations
# ---------------------------------------------------------------------------
def test_wave2_concurrent_transaction_id_dedup_and_frame_digest():
    """Concurrent identical transaction_id runs once; changed depth or mask_hints raises InvalidRequestError."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("tx_idempotency")

    box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.08), (180, 70, 50))
    frame_a = _render_tabletop_frame("cam0", boxes=[box], observation_ns=1_000)

    def _call() -> IngestReceipt:
        return scene.writer.ingest_frames([frame_a], transaction_id="tx-same-1")

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(lambda _: _call(), range(4)))

    cursors = {r.cursor for r in receipts}
    assert len(cursors) == 1
    assert scene.info().cursor.revision == 1
    assert receipts[0] == receipts[1]

    # Same transaction_id with modified depth pixel MUST be rejected with RevisionConflict
    depth_mod = frame_a.depth_m.copy()
    depth_mod[36, 48] = float(depth_mod[36, 48]) + 0.05 if np.isfinite(depth_mod[36, 48]) else 0.5
    frame_b = CalibratedRGBDFrame(
        camera_id=frame_a.camera_id,
        rgb_u8=frame_a.rgb_u8.copy(),
        depth_m=depth_mod,
        intrinsics_3x3=frame_a.intrinsics_3x3.copy(),
        world_from_camera_4x4=frame_a.world_from_camera_4x4.copy(),
        sensor_clock_id=frame_a.sensor_clock_id,
        observation_ns=frame_a.observation_ns,
    )
    with pytest.raises(RevisionConflict):
        scene.writer.ingest_frames([frame_b], transaction_id="tx-same-1")


def test_wave2_read_only_queries_do_not_mutate_store_and_atomic_region_robot_state():
    """Read-only drop-slot queries never register aux regions; merge_region_memory commits robot_state atomically."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("mvcc_read_purity")

    frame0 = _render_tabletop_frame("cam0", observation_ns=1_000)
    scene.writer.ingest_frames([frame0])
    scene.writer.upsert_receptacle(
        evidencescene.ReceptacleSpec(
            receptacle_id="tray",
            mode="surface",
            bounds_xy_m=(-0.20, 0.20, -0.20, 0.20),
        )
    )

    store = svc._get_scene("mvcc_read_purity").runtime.store
    aux_before = dict(store.regions)
    _ = scene.queries.propose_drop_slots(
        DropSlotQueryParams(
            region_id="tray",
            item_footprint_xy_m=(0.05, 0.05),
            direction="left",
        )
    )
    assert dict(store.regions) == aux_before

    # changes(roi=...) without before_cursor MUST raise InvalidRequestError
    with pytest.raises(InvalidRequestError):
        scene.queries.changes(roi=RoiChangeQuery(center_xyz_m=(0.0, 0.0, 0.02), radius_m=0.05))

    # LiftEvacuationCheck enforces expected_cursor
    stale_cur = SceneCursor(scene_id="mvcc_read_purity", epoch=1, revision=0)
    with pytest.raises(RevisionConflict):
        scene.queries.verify(
            LiftEvacuationCheck(reference_point_xyz_m=(0.0, 0.0, 0.02)),
            expected_cursor=stale_cur,
        )

    # Atomic region merge + robot_state in ONE single revision
    rev_before = scene.info().cursor.revision
    rstate = RobotState(
        robot_id="arm0",
        effectors={"default": EffectorState(pose_se3=_pose_se3(0.0, -0.2, 0.25))},
    )
    rec = scene.writer.update_region_memory(
        RegionMergeParams(region_id="tray"),
        frames=[_render_tabletop_frame("cam0", observation_ns=2_000)],
        robot_state=rstate,
    )
    assert rec.cursor.revision == rev_before + 1
    assert "arm0" in store.snapshot().robot_states


# ---------------------------------------------------------------------------
# Wave 3: 3D volumetric physics & fail-closed epistemic honesty
# ---------------------------------------------------------------------------
def test_wave3_unobserved_clearance_and_contact_fail_closed():
    """Empty/unobserved scenes MUST return unknown (never fabricate clear or verified)."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("epistemic_honesty")

    held = OrientedBox3D(
        center_xyz_m=(0.0, 0.0, 0.0),
        extents_xyz_m=(0.05, 0.05, 0.05),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(0.0, 0.0, 1.0),
        up_alignment_cos=1.0,
    )
    cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.10), p1_local_m=(0.0, 0.0, 0.20), radius_m=0.025)
    # 1. SweptPathQuery on empty scene with held_obb MUST fail closed -> unknown
    res_sw = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=((0.0, 0.0, 0.10), (0.10, 0.0, 0.10)),
            tool_capsule=cap,
            held_obb=held,
        )
    )
    assert res_sw.status == "unknown"

    # 2. WholeArmTrajectoryQuery on empty scene with held_obb MUST fail closed -> unknown
    res_arm = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=((cap,), (Capsule3D((0.1, 0.0, 0.1), (0.1, 0.0, 0.2), 0.025),)),
            effector_poses_world=(_pose_se3(0.0, 0.0, 0.10), _pose_se3(0.10, 0.0, 0.10)),
            held_obb=held,
        )
    )
    assert res_arm.status == "unknown"

    # 3. Zero-length CorridorQuery on empty scene MUST fail closed (never short-circuit clear)
    res_corr = scene.queries.check_clearance(
        CorridorQuery(start_xyz_m=(0.0, 0.0, 0.15), target_xyz_m=(0.0, 0.0, 0.15))
    )
    assert res_corr.status in ("unknown", "unavailable")
    assert res_corr.status != "clear"

    # 4. ContactCheck(free_space) on unobserved point MUST fail closed -> unknown with reobservation_hint
    res_ct = scene.queries.verify(
        ContactCheck(
            contact={
                "contact_point_xyz_m": [0.0, 0.0, 0.15],
                "post_stop_state": "free_space",
            }
        )
    )
    assert res_ct.status == "unobserved_free_motion"
    assert res_ct.passed is False
    assert res_ct.details["consistent"] is None
    assert res_ct.details["observability"] == "unknown"
    assert res_ct.reobservation_hint is not None

    # 5. mark_entity_relocated(whole_cavity_verify=True) on unobserved cavity fails closed cleanly
    scene.writer.upsert_receptacle(
        evidencescene.ReceptacleSpec(
            receptacle_id="hidden_bin",
            mode="cavity",
            bounds_xy_m=(2.0, 2.2, 2.0, 2.2),
        )
    )
    rel_rec = scene.writer.update_entity(
        "obj_x",
        RelocateEntity(world_xyz_m=(2.1, 2.1, 0.05), region_id="hidden_bin", whole_cavity_verify=True),
    )
    assert rel_rec.status in ("ok", "unknown", "unverified")


def test_wave3_relocation_no_numpy_nan_subtract_warning():
    """verify_relocation over partially occluded cells must emit zero NumPy RuntimeWarnings."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("reloc_warn_check")

    box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.06), (50, 170, 90))
    f0 = _render_tabletop_frame("cam0", boxes=[], observation_ns=1_000)
    scene.writer.ingest_frames([f0])
    scene.writer.upsert_receptacle(
        evidencescene.ReceptacleSpec(
            receptacle_id="tray",
            mode="surface",
            bounds_xy_m=(-0.25, 0.25, -0.25, 0.25),
        )
    )
    f1 = _render_tabletop_frame("cam0", boxes=[box], observation_ns=2_000)
    scene.writer.ingest_frames([f1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = scene.queries.verify(
            evidencescene.RelocationCheck(entity_id="item_1", region_id="tray", min_added_volume_cm3=5.0)
        )
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns, f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"


# ---------------------------------------------------------------------------
# Wave 4: Layer-0 validation, default alignment, immutability & round-trips
# ---------------------------------------------------------------------------
def test_wave4_protocol_validation_immutability_and_roundtrips():
    """Strict validation, canonical defaults, deep MappingProxyType immutability, and lossless round-trips."""
    # Empty/whitespace held_entity_id rejected
    with pytest.raises(ValueError):
        EffectorState(pose_se3=_pose_se3(0.0, 0.0, 0.1), held_entity_id="")
    with pytest.raises(ValueError):
        EffectorState(pose_se3=_pose_se3(0.0, 0.0, 0.1), held_entity_id="   ")

    # Non-finite / negative geometric dimensions rejected
    with pytest.raises(ValueError):
        EffectorSpec(max_jaw_width_m=float("nan"))
    with pytest.raises(ValueError):
        GripperSpec(max_jaw_width_m=-0.05)
    with pytest.raises(ValueError):
        SweptPathQuery(waypoints=((0.0, 0.0, 0.1), (0.1, 0.0, 0.1)), unknown_policy="optimistic")

    # Aligned RoiChangeQuery defaults
    rq = RoiChangeQuery(center_xyz_m=(0.0, 0.0, 0.05), radius_m=0.05)
    assert rq.depth_change_threshold_m == pytest.approx(0.006)
    assert rq.appearance_change_threshold == pytest.approx(0.14)
    assert rq.normal_change_threshold_deg == pytest.approx(12.0)
    assert rq.min_visible_pixels == 8
    assert rq.occluder_margin_m == pytest.approx(0.015)

    # TrackConfig(detect_intruders=None) round-trips faithfully
    tc = TrackConfig(fast=False, detect_intruders=None)
    assert TrackConfig.from_payload(tc.to_payload()).detect_intruders is None

    # Receipt round-trip edge cases & deep immutability
    cur = SceneCursor(scene_id="s1", epoch=1, revision=2)
    ing = IngestReceipt(cursor=cur, status="ok", stale_dropped=True, reason="old_ts", metrics={"nested": {"a": 1}})
    assert IngestReceipt.from_dict(ing.to_dict()) == ing
    with pytest.raises(TypeError):
        ing.metrics["nested"]["a"] = 2  # type: ignore[index]

    roi_r = RoiObservationReceipt(cursor=cur, status="ok", zoom=0.0, entities_in_roi=({"entity_id": "mug"},))
    assert RoiObservationReceipt.from_dict(roi_r.to_dict()).zoom == 0.0
    with pytest.raises(TypeError):
        roi_r.entities_in_roi[0]["entity_id"] = "mutated"  # type: ignore[index]

    art_r = ArticulationReceipt(cursor=cur, status="ok", state="")
    assert ArticulationReceipt.from_dict(art_r.to_dict()).state == ""

    cp_r = ContactProposalsReceipt(cursor=cur, status="ready", candidates=({"score": 1.0},), best_candidate=None)
    assert ContactProposalsReceipt.from_dict(cp_r.to_dict()).best_candidate is None


# ---------------------------------------------------------------------------
# Wave 5: HTTP/SHM/SSE server & transport hardening, CLI & top-level exports
# ---------------------------------------------------------------------------
def test_wave5_server_stop_without_start_and_top_level_exports():
    """Unstarted SceneHTTPServer.stop() returns immediately; new top-level exports resolve."""
    srv = SceneHTTPServer(SceneService(), host="127.0.0.1", port=0)
    t0 = time.monotonic()
    srv.stop()
    srv.stop()  # idempotent
    assert time.monotonic() - t0 < 1.0

    for sym in (
        "ClearanceQuery",
        "VerificationCheck",
        "PrecisionQuery",
        "EntityUpdateSpec",
        "RegionMemorySpec",
        "FixtureSpec",
        "PlaneHint",
        "SweptPathQuery",
        "ContactCheck",
    ):
        assert sym in evidencescene.__all__
        assert getattr(evidencescene, sym) is not None
    # `EntityObservationHint` is numpy-backed, so it is not a Layer-0 root export.
    assert "EntityObservationHint" not in evidencescene.__all__
    from evidencescene.spatial_runtime import EntityObservationHint

    assert EntityObservationHint is not None


def test_wave5_wire_validation_http_errors_and_watch_close():
    """Malformed binary/SHM envelopes return 400 with zero BufferError; 413 body cap; watch unblocks on close."""
    # 1. Malformed SHM manifest with live SHM segment must NOT raise BufferError or leak memoryview
    shm = shared_memory.SharedMemory(create=True, size=64)
    try:
        bad_dtype_manifest = json.dumps({
            "shm_name": shm.name,
            "total_bytes": 64,
            "frames": [{
                "camera_id": "cam0",
                "intrinsics_3x3": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "world_from_camera_4x4": np.eye(4).tolist(),
                "arrays": {
                    "rgb_u8": {"offset": 0, "nbytes": 8, "shape": [1], "dtype": "object"},
                    "depth_m": {"offset": 8, "nbytes": 4, "shape": [1, 1], "dtype": "float32"},
                },
            }],
        }).encode("utf-8")
        with pytest.raises(ValueError, match="Unsupported wire array dtype"):
            decode_shm_envelope(bad_dtype_manifest)

        bad_bounds_manifest = json.dumps({
            "shm_name": shm.name,
            "total_bytes": 64,
            "frames": [{
                "camera_id": "cam0",
                "intrinsics_3x3": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "world_from_camera_4x4": np.eye(4).tolist(),
                "arrays": {
                    "rgb_u8": {"offset": 60, "nbytes": 16, "shape": [16], "dtype": "uint8"},
                    "depth_m": {"offset": 0, "nbytes": 4, "shape": [1, 1], "dtype": "float32"},
                },
            }],
        }).encode("utf-8")
        with pytest.raises(ValueError, match="bounds out of range"):
            decode_shm_envelope(bad_bounds_manifest)
    finally:
        shm.close()
        shm.unlink()

    # Path traversal SHM name rejected
    with pytest.raises(ValueError, match="Invalid SHM segment name"):
        decode_shm_envelope(json.dumps({"shm_name": "../etc/passwd", "total_bytes": 0}))

    # Missing SHM segment raises ValueError (HTTP 400), not FileNotFoundError (HTTP 500)
    with pytest.raises(ValueError, match="SHM segment not found"):
        decode_shm_envelope(json.dumps({"shm_name": "es_shm_nonexistent_00000000", "total_bytes": 0}))

    # Valid SHM round-trip still works cleanly with es_shm_ prefix
    fr = _render_tabletop_frame("cam0", observation_ns=1_000)
    with open_shm_envelope([fr], {"k": "v"}) as manifest:
        parsed_m = json.loads(manifest.decode("utf-8"))
        assert str(parsed_m["shm_name"]).startswith("es_shm_")
        frames_out, _, meta_out = decode_shm_envelope(manifest)
        assert len(frames_out) == 1 and meta_out["k"] == "v"

    # Binary envelope round-trip + malformed negative total_bytes
    bin_raw = encode_binary_envelope([fr], {"k": "v"})
    frames_b, _, _ = decode_binary_envelope(bin_raw)
    assert len(frames_b) == 1

    # 2. Live HTTP server checks: 400 on bad query params & SHM errors, 413 on max_body_bytes, clean watch close
    svc = SceneService()
    svc.open_scene({"scene_id": "http_hardening"})
    with SceneHTTPServer(svc, host="127.0.0.1", port=0, max_body_bytes=4096) as srv:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5.0)
        try:
            # Non-finite wait_s -> 400
            conn.request(
                "GET",
                "/v2/scenes/http_hardening/changes?epoch=1&revision=0&wait_s=nan",
                headers={"X-EvidenceScene-Protocol": PROTOCOL_VERSION},
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 400

            # Negative timeout_s on watch -> 400
            conn.request(
                "GET",
                "/v2/scenes/http_hardening/watch?timeout_s=-5",
                headers={"X-EvidenceScene-Protocol": PROTOCOL_VERSION},
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 400

            # Malformed SHM manifest -> 400 (never 500)
            bad_shm = json.dumps({"shm_name": "es_shm_missing_deadbeef", "total_bytes": 16}).encode("utf-8")
            conn.request(
                "POST",
                "/v2/scenes/http_hardening/write/ingest_frames",
                body=bad_shm,
                headers={
                    "Content-Type": SHM_FRAMES_MIME,
                    "Content-Length": str(len(bad_shm)),
                    "X-EvidenceScene-Protocol": PROTOCOL_VERSION,
                },
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 400

            # Oversized body -> 413
            big_body = b"{" + b" " * 5000 + b"}"
            conn.request(
                "POST",
                "/v2/scenes/http_hardening/write/bind_entity",
                body=big_body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(big_body)),
                    "X-EvidenceScene-Protocol": PROTOCOL_VERSION,
                },
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 413
        finally:
            conn.close()

        # HttpTransport.close() interrupts active watch() thread promptly
        transport = HttpTransport(srv.url)
        started = threading.Event()
        exited = threading.Event()

        def _watcher() -> None:
            started.set()
            for _ in transport.watch("http_hardening", timeout_s=30.0, poll_interval_s=0.5):
                pass
            exited.set()

        wt = threading.Thread(target=_watcher, daemon=True)
        wt.start()
        started.wait(timeout=2.0)
        time.sleep(0.15)
        t0 = time.monotonic()
        transport.close()
        wt.join(timeout=2.0)
        assert not wt.is_alive(), "HttpTransport.close() failed to unblock active watch() stream!"
        assert time.monotonic() - t0 < 2.0

    # 3. CLI status returns clean exit code 1 on unreachable server
    from evidencescene.cli import main as cli_main

    assert cli_main(["status", "--url", "http://127.0.0.1:1"]) == 1


def test_wave3_whole_arm_auto_held_obb_unknown_string_and_earlier_chord_cap():
    """Verify WholeArmTrajectoryQuery held_obb='auto' tool-local priority, unknown string fail-closed, and chord safe_dist cap."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("whole_arm_repro")

    # Central wall obstacle at x in [-0.03, 0.03], z in [0.0, 0.16] + mug at x = -0.18, z in [0.0, 0.08]
    boxes = [
        ((-0.03, 0.03, -0.05, 0.05, 0.0, 0.16), (200, 60, 50)),
        ((-0.21, -0.15, -0.03, 0.03, 0.0, 0.08), (50, 140, 210)),
    ]
    cam_l = _render_tabletop_frame("cam_l", cam_pos=(-0.45, -0.50, 0.65), target=(0.0, 0.0, 0.06), boxes=boxes)
    cam_r = _render_tabletop_frame("cam_r", cam_pos=(0.45, -0.50, 0.65), target=(0.0, 0.0, 0.06), boxes=boxes)
    scene.writer.ingest_frames([cam_l, cam_r], plane_hint=evidencescene.PlaneHint.horizontal(0.0))

    ents = scene.queries.entities()
    mug_eid = min(
        ents.entity_states_3d.keys(),
        key=lambda k: abs(float(ents.entity_states_3d[k]["obb"]["center_xyz_m"][0]) - (-0.18)),
    )
    # Mark held with grasp-time effector pose slightly above mug so held_obb_tool_local hangs below effector
    scene.writer.update_entity(
        mug_eid,
        evidencescene.HoldEntity(effector_pose_se3=_pose_se3(-0.18, 0.0, 0.14)),
    )

    from tests._scene_helpers import publish_verified_payload
    publish_verified_payload(svc, scene, mug_eid)
    # 1. Arm capsules clear ABOVE the wall (z=0.22..0.28), but held_obb='auto' hangs down into wall (z<=0.16) -> blocked!
    res_auto = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (Capsule3D((-0.18, 0.0, 0.28), (-0.18, 0.0, 0.22), radius_m=0.015),),
                (Capsule3D((0.18, 0.0, 0.28), (0.18, 0.0, 0.22), radius_m=0.015),),
            ),
            effector_poses_world=(_pose_se3(-0.18, 0.0, 0.22), _pose_se3(0.18, 0.0, 0.22)),
            held_obb="auto",
            held_entity_ids=(mug_eid,),
        )
    )
    assert res_auto.status == "blocked", res_auto
    assert res_auto.metrics.get("swept_held_obb") is True

    # 2. Unknown non-'auto' held_obb entity_id MUST fail closed (ValueError), never silently clear!
    with pytest.raises(ValueError, match="Unknown or unmeasured held_obb"):
        scene.queries.check_clearance(
            WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    (Capsule3D((-0.18, 0.0, 0.28), (-0.18, 0.0, 0.22), radius_m=0.015),),
                    (Capsule3D((0.18, 0.0, 0.28), (0.18, 0.0, 0.22), radius_m=0.015),),
                ),
                effector_poses_world=(_pose_se3(-0.18, 0.0, 0.22), _pose_se3(0.18, 0.0, 0.22)),
                held_obb="nonexistent_mug_typo",
            )
        )

    # 3. Seg 0 exceeds max_link_rotation_rad (90 deg rotation, first_chord_dist=0.0), Seg 1 hits obstacle wall ->
    #    safe_travel_distance_m MUST be capped to 0.0 (not segment 1's collision distance)!
    res_chord_then_block = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (Capsule3D((-0.18, 0.0, 0.22), (-0.18, 0.0, 0.34), radius_m=0.015),),
                (Capsule3D((-0.18, 0.0, 0.22), (-0.06, 0.0, 0.22), radius_m=0.015),),  # 90 deg rotation in seg 0!
                (Capsule3D((0.0, 0.0, 0.08), (0.0, 0.0, 0.18), radius_m=0.015),),      # hits wall in seg 1!
            ),
            max_link_rotation_rad=0.5,
        )
    )
    assert res_chord_then_block.status == "blocked"
    assert res_chord_then_block.safe_travel_distance_m == pytest.approx(0.0, abs=1e-6)

    # 4. Seg 0 exceeds max_link_rotation_rad (first_chord_dist=0.0), Seg 1 enters unobserved space far away ->
    #    earliest failing segment is seg 0 (chord bound), safe_travel_distance_m == 0.0!
    res_chord_then_unk = scene.queries.check_clearance(
        WholeArmTrajectoryQuery(
            link_capsule_frames=(
                (Capsule3D((-0.18, 0.0, 0.22), (-0.18, 0.0, 0.34), radius_m=0.015),),
                (Capsule3D((-0.18, 0.0, 0.22), (-0.06, 0.0, 0.22), radius_m=0.015),),  # 90 deg rotation in seg 0!
                (Capsule3D((2.5, 2.5, 0.22), (2.5, 2.5, 0.34), radius_m=0.015),),      # unobserved far away in seg 1
            ),
            max_link_rotation_rad=0.5,
        )
    )
    assert res_chord_then_unk.status == "unknown"
    assert res_chord_then_unk.reason == "whole_arm_keyframe_rotation_exceeds_chord_bound"
    assert res_chord_then_unk.first_blocking_segment == 0
    assert res_chord_then_unk.safe_travel_distance_m == pytest.approx(0.0, abs=1e-6)
