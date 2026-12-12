"""Shared deterministic synthetic calibrated RGB-D raycasters for EvidenceScene tests."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from evidencescene import ContactProposalsReceipt
from evidencescene.client import SceneClient
from evidencescene.service import SceneService
from evidencescene.spatial_relations import CalibratedCameraObservation


def make_lookat_pose(
    cam_pos: Sequence[float],
    target: Sequence[float],
    *,
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], np.ndarray]:
    """Return ``(pos_xyz, quat_wxyz, T_wc_4x4)`` in OpenCV camera convention (+X right, +Y down, +Z forward)."""
    pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    tgt = np.asarray(target, dtype=np.float64).reshape(3)
    fwd = tgt - pos
    fwd /= max(1e-12, float(np.linalg.norm(fwd)))
    up = np.asarray(up_hint, dtype=np.float64).reshape(3)
    if abs(float(np.dot(fwd, up))) > 0.99:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up)
    right /= max(1e-12, float(np.linalg.norm(right)))
    down = np.cross(fwd, right)
    rot = np.column_stack([right, down, fwd])
    q_xyzw = Rotation.from_matrix(rot).as_quat()
    quat = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return (float(pos[0]), float(pos[1]), float(pos[2])), quat, T


def render_box_scene_rgbd(
    *,
    camera_id: str,
    cam_pos: Sequence[float],
    target: Sequence[float],
    boxes: Sequence[dict[str, Any]],
    width: int = 160,
    height: int = 120,
    fx: float = 160.0,
    fy: float = 160.0,
    table_z: float = 0.0,
    table_rgb: tuple[int, int, int] = (200, 200, 200),
    exclude_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    camera_role: str = "fixed",
    observation_ns: int = 1_000_000_000,
    clock_id: str = "sim_clock",
    max_depth_m: float = 6.0,
) -> tuple[CalibratedCameraObservation, dict[str, np.ndarray]]:
    """Ray-cast axis-aligned or yaw-rotated 3D boxes on a flat table into a calibrated RGB-D frame.

    Each entry in ``boxes`` accepts:
      - ``id`` (str): key returned in ``masks_by_id``
      - ``bounds``: ``(x0, x1, y0, y1, z0, z1)`` for axis-aligned boxes, OR
      - ``center``, ``extents``, optional ``yaw_rad`` (default 0.0) for yaw-rotated OBBs
      - ``rgb``: ``(r, g, b)`` uint8 color
    """
    pos, quat, T_wc = make_lookat_pose(cam_pos, target)
    cx, cy = 0.5 * width, 0.5 * height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_wc = T_wc[:3, :3]
    orig = T_wc[:3, 3]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    dirs_w = dirs_c @ R_wc.T  # (H, W, 3)

    # Intersect horizontal table z = table_z
    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)

    dz = dirs_w[:, :, 2]
    hit_tbl = dz < -1e-6
    t_tbl = np.where(hit_tbl, (float(table_z) - orig[2]) / np.where(hit_tbl, dz, -1.0), np.inf)
    ok_tbl = hit_tbl & (t_tbl > 0.05) & (t_tbl < 6.0)
    t_best = np.where(ok_tbl, t_tbl, t_best)
    rgb[ok_tbl] = np.asarray(table_rgb, dtype=np.uint8)

    # Intersect each box (slab method in box local coordinates)
    for bi, box in enumerate(boxes):
        if "bounds" in box:
            x0, x1, y0, y1, z0, z1 = (float(v) for v in box["bounds"])
            ctr = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)], dtype=np.float64)
            half = np.array([0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)], dtype=np.float64)
            yaw = float(box.get("yaw_rad", 0.0))
        else:
            ctr = np.asarray(box["center"], dtype=np.float64).reshape(3)
            half = 0.5 * np.asarray(box["extents"], dtype=np.float64).reshape(3)
            yaw = float(box.get("yaw_rad", 0.0))

        c_y, s_y = math.cos(-yaw), math.sin(-yaw)
        R_inv = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        o_loc = R_inv @ (orig - ctr)
        d_loc = dirs_w @ R_inv.T

        tmin = np.full((height, width), -np.inf, dtype=np.float64)
        tmax = np.full((height, width), np.inf, dtype=np.float64)
        valid_slab = np.ones((height, width), dtype=bool)
        for ax in range(3):
            da = d_loc[:, :, ax]
            oa = o_loc[ax]
            ha = half[ax]
            par = np.abs(da) < 1e-12
            if oa < -ha or oa > ha:
                valid_slab &= ~par
            inv_d = np.where(par, 1.0, 1.0 / np.where(par, 1.0, da))
            t1 = (-ha - oa) * inv_d
            t2 = (ha - oa) * inv_d
            lo = np.minimum(t1, t2)
            hi = np.maximum(t1, t2)
            tmin = np.where(par, tmin, np.maximum(tmin, lo))
            tmax = np.where(par, tmax, np.minimum(tmax, hi))

        t_hit = np.where(tmin > 0.05, tmin, tmax)
        hit = valid_slab & (tmax >= np.maximum(tmin, 0.05)) & (t_hit > 0.05) & (t_hit < t_best)
        if np.any(hit):
            t_best = np.where(hit, t_hit, t_best)
            rgb[hit] = np.asarray(box.get("rgb", (180, 60, 40)), dtype=np.uint8)
            hit_id = np.where(hit, bi, hit_id)

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
    masks_by_id: dict[str, np.ndarray] = {}
    for bi, box in enumerate(boxes):
        bid = str(box.get("id", f"box_{bi}"))
        masks_by_id[bid] = (hit_id == bi)

    frame = CalibratedCameraObservation(
        camera_id=camera_id,
        observation_id=f"{camera_id}_{observation_ns}",
        rgb=rgb,
        depth_m=depth_m,
        intrinsics_matrix=K,
        camera_position_m=pos,
        camera_quaternion_wxyz=quat,
        sensor_clock_id=clock_id,
        observation_ns=observation_ns,
        camera_convention="opencv",
        camera_role=camera_role,
        exclude_mask=exclude_mask,
        valid_mask=valid_mask,
        max_depth_m=max_depth_m,
    )
    return frame, masks_by_id


def open_in_process_scene(scene_id: str = "test_scene") -> tuple[SceneService, SceneClient, Any]:
    """Create a fresh in-process SceneService + SceneClient + SceneHandle."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene(scene_id)
    return svc, client, scene


def assert_unverified_contact(receipt: ContactProposalsReceipt, reason: str = "contact_region_unresolved") -> None:
    """Geometric candidates remain inspectable when the terminal contact lacks evidence."""
    assert receipt.status == "unknown", receipt
    assert receipt.reason == reason and receipt.reobservation_hint, receipt
    assert receipt.best_candidate == receipt.candidates[0]
    assert receipt.best_candidate["approach_clearance"]["decision"] == "unknown"


def publish_verified_payload(service, scene, entity_id):
    """Supply a reconciled lifecycle fixture to isolate downstream geometry tests."""
    from dataclasses import replace

    store = service.get_runtime(scene.scene_id).store
    snap = store.snapshot()
    record = snap.entity_lifecycles[entity_id]
    assert record.state == "held_by_effector"
    assert record.effector_id
    store.publish_entity_lifecycle(snap.cursor, replace(
        record, attachment_verified=True, last_verified_cursor=snap.cursor,
        metrics={"robot_id": "default", **record.metrics, "attachment_evidence": "synthetic_fixture"},
    ))
