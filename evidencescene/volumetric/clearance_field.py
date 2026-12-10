"""Multi-frame 3D swept collision & tri-state clearance field (EvidenceScene v4 Pillar 2).

Implements ``VolumetricClearanceField`` and ``check_swept_clearance``:
- Multi-frame voxel occupancy fusion with calibrated depth-ray dynamic free-space carving
  (respecting ``valid_mask`` and ``exclude_mask``).
- Exact swept tool capsule(s) + rotated held-object OBB collision queries along arbitrary
  3D waypoints (translation interpolation + quaternion SLERP for SE(3) waypoints).
- Strict tri-state epistemic clearance (``occupied`` / ``observed_free`` / ``unknown``):
  under the default ``unknown_policy="conservative"``, unobserved/occluded blind pockets
  along a swept path cap ``safe_travel_distance_m`` and return ``decision="unknown"``
  with a structured reobservation hint — never silently reporting ``"clear"``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import hashlib
import json
import math
import threading
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.clearance_primitives import (
    CLEARANCE_DECISIONS,
    HELD_OBB_FRAMES,
    UNKNOWN_POLICIES,
    Capsule3D,
    SweptCollisionVerdict,
    SweptSegmentResult,
    _OFFSETS_27,
    _ClearanceFieldSnapshot,
    _box_sdf_points,
    _build_clearance_reobservation_hint,
    _capsule_sdf_points,
    _classify_probes_in_localized_exclude_mask,
    _classify_probes_in_self_robot_capsules,
    _classify_probes_observed_free,
    _classify_probes_observed_free_detailed,
    _classify_unobserved_probes_cause,
    _denoise_isolated_voxels,
    _evaluate_grasp_proposals_clearance_core,
    _evaluate_tool_pose_clearance_core,
    _freeze_view_adapter,
    _interpolate_se3_segment,
    _normalize_waypoint_se3,
    _obb_local_probes,
    _obb_local_probes_from_parts,
    _pack_voxel_keys,
    _view_calibration_sig,
    _view_content_sig,
    mask_points_in_world_capsules,
    normalize_world_capsules,
    robot_capsule_pad_m,
    summarize_camera_repositioning,
    summarize_swept_observability,
    swept_segment_observability_status,
)
from evidencescene.volumetric.free_history import (
    DEFAULT_MAX_CONTINUITY_GAP_NS,
    DEFAULT_MAX_HISTORY_AGE_NS,
    RegisteredFreeExposure,
    classify_probes_free_from_registered_history,
    update_registered_free_history,
)
from evidencescene.volumetric.geometry_ops import (
    _backproject_view_points,
    _backproject_view_points_with_rc,
    _classify_swept_collision_phase,
    _resolve_swept_goal_exclusion,
)
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    ObjectState3D,
    OrientedBox3D,
    _cursor_to_dict,
)
from evidencescene.volumetric.probe_clearance import (
    build_voronoi_entity_voxel_keys,
    collect_entity_surface_cache,
    dispatch_dual_hypothesis_probe,
)
from evidencescene.volumetric.terminal_contact_clearance import dispatch_candidate_bound_terminal_clearance
from evidencescene.volumetric.whole_arm_clearance import evaluate_whole_arm_clearance
from evidencescene.volumetric.whole_arm_field_entry import (
    check_whole_arm_clearance as _check_whole_arm_clearance_entry,
)


class VolumetricClearanceField:
    """Persistent multi-frame 3D occupancy & tri-state swept clearance field with selective invalidation."""

    def __init__(
        self,
        *,
        voxel_size_m: float = 0.008,
        max_voxels: int = 40000,
        max_retained_versions: int = 32,
        min_voxel_neighbors: int = 2,
        denoise_radius_m: float | None = None,
    ) -> None:
        if not math.isfinite(voxel_size_m) or voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be finite and positive")
        self.voxel_size_m = float(voxel_size_m)
        self.max_voxels = max(256, int(max_voxels))
        self.max_retained_versions = max(1, int(max_retained_versions))
        self.min_voxel_neighbors = max(0, int(min_voxel_neighbors))
        self.denoise_radius_m = (
            float(denoise_radius_m)
            if denoise_radius_m is not None
            else max(3.0 * self.voxel_size_m, 0.024)
        )
        self._snap_lock = threading.RLock()
        self._version = 0
        self._voxel_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._voxel_xyz: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._tree: cKDTree | None = None
        self._views_by_cam: dict[str, CalibratedViewAdapter] = {}
        self._camera_owned_keys: dict[str, dict[tuple[str, str], np.ndarray]] = {}
        self._entity_voxel_keys: dict[str, np.ndarray] = {}
        self._entity_surface_pts: dict[str, np.ndarray] = {}
        self._cam_voxels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._view_signatures: dict[str, tuple[bytes, bytes]] = {}
        self._snapshots: dict[int, _ClearanceFieldSnapshot] = {}
        self._snapshot_order: deque[int] = deque()
        self._trees_by_version: dict[int, cKDTree] = {}
        self._pinned_versions: dict[int, int] = {}
        self._last_capsules_sig: bytes = b""
        self._last_robot_link_capsules: tuple[Capsule3D, ...] = ()
        self._active_exposures: dict[str, RegisteredFreeExposure] = {}
        self._free_history_by_cam: dict[str, tuple[RegisteredFreeExposure, ...]] = {}
        self._history_invalidations: dict[str, str] = {}
        self._rebuild_count = 0
        self._cache_reuse_count = 0
        self._calibration_invalidations = 0
        self._carved_voxels_total = 0
        self._denoised_voxels_total = 0

    @property
    def version(self) -> int:
        return self._version

    @property
    def occupied_voxel_count(self) -> int:
        return int(len(self._voxel_xyz))

    def has_version(self, field_version: int) -> bool:
        with self._snap_lock:
            return int(field_version) in self._snapshots

    def pin_version(self, field_version: int) -> bool:
        with self._snap_lock:
            ver = int(field_version)
            if ver not in self._snapshots:
                return False
            self._pinned_versions[ver] = self._pinned_versions.get(ver, 0) + 1
            return True

    def unpin_version(self, field_version: int) -> None:
        with self._snap_lock:
            ver = int(field_version)
            cnt = self._pinned_versions.get(ver, 0)
            if cnt <= 1:
                self._pinned_versions.pop(ver, None)
            else:
                self._pinned_versions[ver] = cnt - 1

    def cache_stats(self) -> dict[str, Any]:
        with self._snap_lock:
            return {
                "version": int(self._version),
                "rebuild_count": int(self._rebuild_count),
                "cache_reuse_count": int(self._cache_reuse_count),
                "calibration_invalidations": int(self._calibration_invalidations),
                "carved_voxels_total": int(self._carved_voxels_total),
                "denoised_voxels_total": int(self._denoised_voxels_total),
                "retained_versions": len(self._snapshots),
                "max_retained_versions": int(self.max_retained_versions),
                "occupied_voxel_count": int(len(self._voxel_xyz)),
            }

    def reset(self) -> None:
        with self._snap_lock:
            self._version = 0
            self._voxel_keys = np.empty((0,), dtype=np.int64)
            self._voxel_xyz = np.empty((0, 3), dtype=np.float64)
            self._tree = None
            self._views_by_cam.clear()
            self._cam_voxels.clear()
            self._camera_owned_keys.clear()
            self._entity_voxel_keys.clear()
            self._entity_surface_pts.clear()
            self._view_signatures.clear()
            self._snapshots.clear()
            self._snapshot_order.clear()
            self._trees_by_version.clear()
            self._pinned_versions.clear()
            self._last_capsules_sig = b""
            self._last_robot_link_capsules = ()
            self._active_exposures.clear()
            self._free_history_by_cam.clear()
            self._history_invalidations.clear()
            self._rebuild_count = 0
            self._cache_reuse_count = 0
            self._calibration_invalidations = 0
            self._carved_voxels_total = 0
            self._denoised_voxels_total = 0

    def invalidate_free_history(self, *, reason: str = "explicit_invalidation") -> None:
        """Publish a HEAD without free-space history, preserving retained historical versions."""
        with self._snap_lock:
            cams = set(self._free_history_by_cam.keys()) | set(self._active_exposures.keys())
            if not cams:
                return
            self._free_history_by_cam.clear()
            self._active_exposures.clear()
            self._history_invalidations = {cid: str(reason) for cid in cams}
            previous = self._snapshots.get(self._version)
            if previous is not None:
                self._version += 1
                self._publish_snapshot(replace(
                    previous, version=self._version, free_history_by_cam=MappingProxyType({}),
                    history_invalidations=MappingProxyType(dict(self._history_invalidations)),
                ))

    def snapshot_free_history(
        self,
        field_version: int | None = None,
    ) -> tuple[Mapping[str, tuple[CalibratedViewAdapter, ...]], Mapping[str, str]]:
        """Return ``(free_history_by_cam, history_invalidations)`` pinned to ``field_version`` (or HEAD)."""
        with self._snap_lock:
            snap = self._snapshots.get(int(field_version) if field_version is not None else self._version)
            if snap is None:
                return MappingProxyType({}), MappingProxyType({})
            return snap.free_history_by_cam, snap.history_invalidations

    def snapshot_entity_voxel_keys(
        self,
        field_version: int | None = None,
    ) -> Mapping[str, np.ndarray]:
        """Return per-entity measured surface voxel keys pinned to ``field_version`` (or HEAD)."""
        with self._snap_lock:
            snap = self._snapshots.get(int(field_version) if field_version is not None else self._version)
            if snap is None:
                return MappingProxyType({})
            return snap.entity_voxel_keys

    def snapshot_entity_surface_points(
        self,
        field_version: int | None = None,
    ) -> Mapping[str, np.ndarray]:
        """Return per-entity measured 3D surface points pinned to ``field_version`` (or HEAD)."""
        with self._snap_lock:
            snap = self._snapshots.get(int(field_version) if field_version is not None else self._version)
            if snap is None:
                return MappingProxyType({})
            return snap.entity_surface_pts

    def snapshot_voxel_components(self, entity_id: str, cursor: Any, field_version: int) -> dict[str, Any]:
        """Partition measured entity cells at one retained revision with 26-neighbour connectivity."""
        with self._snap_lock:
            snap = self._snapshots.get(field_version)
            if snap is None:
                raise KeyError(field_version)
            keys = snap.entity_voxel_keys.get(entity_id)
        if keys is None or not len(keys):
            return {"status": "unknown", "reason": "entity_voxel_ownership_unobserved"}

        # Packed keys use 21 bits per signed grid coordinate. Connected components
        # cannot cross an axis boundary by wrapping around the packed representation.
        offset = 1 << 20
        mask = (1 << 21) - 1
        cells = np.stack((keys >> 42, (keys >> 21) & mask, keys & mask), axis=1) - offset
        remaining = set(map(tuple, cells.tolist()))
        neighbours = tuple((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1)
                           for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0))
        components = []
        while remaining:
            seed = remaining.pop()
            pending = [seed]
            members = []
            while pending:
                cell = pending.pop()
                members.append(cell)
                for dx, dy, dz in neighbours:
                    other = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                    if other in remaining:
                        remaining.remove(other)
                        pending.append(other)
            members.sort()
            # Cursor, owner and the lexicographically first cell uniquely name this
            # component. The ID can appear as an endpoint of a cursor-scoped relation.
            identity = [cursor.scene_id, cursor.epoch, cursor.revision, entity_id, members[0]]
            digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
            components.append({"component_id": "voxel-component:" + digest, "cells_ijk": members})
        components.sort(key=lambda c: (-len(c["cells_ijk"]), c["cells_ijk"][0]))
        edges = [{"relation": "voxel_component_of", "subject_id": component["component_id"], "object_id": entity_id}
                 for component in components]
        return {"status": "ok", "voxel_size_m": self.voxel_size_m, "connectivity": 26,
                "components": components, "relation_edges": edges}

    def snapshot_non_entity_voxel_xyz(
        self,
        entity_id: str,
        field_version: int | None = None,
    ) -> np.ndarray:
        """Return all occupied voxel centers NOT owned by ``entity_id`` at ``field_version``."""
        with self._snap_lock:
            snap = self._snapshots.get(int(field_version) if field_version is not None else self._version)
        if snap is None or len(snap.voxel_xyz) == 0:
            return np.empty((0, 3), dtype=np.float64)
        t_keys = snap.entity_voxel_keys.get(str(entity_id))
        if t_keys is None or len(t_keys) == 0:
            return snap.voxel_xyz
        return snap.voxel_xyz[~np.isin(snap.voxel_keys, t_keys, assume_unique=True)]

    def integrate_views(
        self,
        views: Sequence[CalibratedViewAdapter],
        *,
        stride: int = 2,
        carve_free_space: bool = True,
        replace_views: bool = False,
        carve_margin_m: float = 0.020,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        invalidate_free_history: bool = False,
        entity_surface_points: Mapping[str, np.ndarray] | None = None,
        entity_masks_by_camera: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        nested_parents_by_child: Mapping[str, frozenset[str]] | None = None,
    ) -> int:
        """Selectively fuse changed RGB-D frames, invalidate stale calibrations, and pin an immutable field version."""
        if not views:
            if invalidate_free_history:
                self.invalidate_free_history(reason="explicit_invalidation")
            return self._version

        norm_robot_caps = normalize_world_capsules(robot_link_capsules_world)
        if norm_robot_caps:
            cap_arr = np.array(
                [[*c.p0_local_m, *c.p1_local_m, c.radius_m] for c in norm_robot_caps],
                dtype=np.float64,
            )
            caps_sig = hashlib.blake2b(cap_arr.tobytes(), digest_size=16).digest()
        else:
            caps_sig = b""
        caps_changed = caps_sig != self._last_capsules_sig

        history_changed = False
        step_invalidations: dict[str, str] = {}
        if invalidate_free_history:
            if self._free_history_by_cam or self._active_exposures:
                history_changed = True
            for cid in set(self._free_history_by_cam.keys()) | set(self._active_exposures.keys()) | {v.camera_id for v in views}:
                step_invalidations[cid] = "explicit_invalidation"
            self._free_history_by_cam.clear()
            self._active_exposures.clear()

        incoming_ids = {v.camera_id for v in views}
        removed_cams = (
            [cid for cid in list(self._views_by_cam.keys()) if cid not in incoming_ids]
            if replace_views
            else []
        )

        changed_views: list[CalibratedViewAdapter] = []
        cal_changed_ids: set[str] = set()
        new_sigs: dict[str, tuple[bytes, bytes]] = {}
        for view in views:
            cal_sig = _view_calibration_sig(view)
            content_sig = _view_content_sig(view)
            new_sigs[view.camera_id] = (cal_sig, content_sig)
            prev_sig = self._view_signatures.get(view.camera_id)
            if prev_sig == (cal_sig, content_sig) and not caps_changed:
                # If this camera already holds registered free-space history, check whether the
                # repeated buffer represents a duplicate capture, uncalibrated source, or elapsed gap.
                existing_h = self._free_history_by_cam.get(view.camera_id)
                if existing_h:
                    prev_exp = self._active_exposures.get(view.camera_id)
                    inv_r: str | None = None
                    if str(view.pose_source) != "calibrated_known":
                        inv_r = "uncalibrated_pose_source"
                    elif prev_exp is not None and view.sensor_clock_id != prev_exp.view.sensor_clock_id:
                        inv_r = "sensor_clock_changed"
                    elif (
                        prev_exp is not None
                        and view.observation_ns is not None
                        and prev_exp.view.observation_ns is not None
                        and int(view.observation_ns) != int(prev_exp.view.observation_ns)
                    ):
                        dt_ns = int(view.observation_ns) - int(prev_exp.view.observation_ns)
                        if dt_ns <= 0:
                            inv_r = "non_monotonic_timestamp"
                        elif dt_ns > DEFAULT_MAX_CONTINUITY_GAP_NS:
                            inv_r = "continuity_gap_exceeded"
                        else:
                            inv_r = "duplicate_capture"
                    if inv_r is not None:
                        self._free_history_by_cam.pop(view.camera_id, None)
                        step_invalidations[view.camera_id] = inv_r
                        history_changed = True
                continue
            if prev_sig is not None and prev_sig[0] != cal_sig:
                cal_changed_ids.add(view.camera_id)
            changed_views.append(_freeze_view_adapter(view))

        new_ek, new_ep, entity_keys_changed = collect_entity_surface_cache(
            entity_surface_points=entity_surface_points,
            views=views,
            stride=stride,
            voxel_size_m=self.voxel_size_m,
            prev_keys=self._entity_voxel_keys,
            entity_masks_by_camera=entity_masks_by_camera,
            nested_parents_by_child=nested_parents_by_child,
        )
        if entity_keys_changed:
            self._entity_voxel_keys = new_ek
            self._entity_surface_pts = new_ep

        # Static-scene fast path: identical calibrations, payloads & robot capsules reuse exact current version!
        if not changed_views and not removed_cams and not caps_changed and not history_changed and not entity_keys_changed and self._version > 0:
            self._cache_reuse_count += 1
            return self._version

        inv_v = 1.0 / self.voxel_size_m
        robot_cap_filtered = 0

        # 1. Remove dropped cameras (if replace_views) and purge voxels from calibration-invalidated cameras
        for cid in removed_cams:
            self._views_by_cam.pop(cid, None)
            self._cam_voxels.pop(cid, None)
            self._camera_owned_keys.pop(cid, None)
            self._view_signatures.pop(cid, None)
            self._free_history_by_cam.pop(cid, None)
            self._active_exposures.pop(cid, None)

        for cid in cal_changed_ids:
            self._cam_voxels.pop(cid, None)
            self._camera_owned_keys.pop(cid, None)
            self._free_history_by_cam.pop(cid, None)
            self._calibration_invalidations += 1

        # 1b. Update calibrated multi-exposure registered free-space history (fail-closed on any scene change!)
        pending_hist: dict[str, tuple[RegisteredFreeExposure, ...]] = {}
        pending_active: dict[str, RegisteredFreeExposure] = {}
        purge_all_history = False
        for view in changed_views:
            cid = view.camera_id
            cal_sig, content_sig = new_sigs[cid]
            prev_exp = self._active_exposures.get(cid)
            prev_hist = self._free_history_by_cam.get(cid, ())
            new_hist, inv_r, purge_all = update_registered_free_history(
                prev_exp,
                view,
                norm_robot_caps,
                cal_sig,
                content_sig,
                prev_hist,
                voxel_size_m=self.voxel_size_m,
            )
            if inv_r is not None:
                step_invalidations[cid] = inv_r
            if purge_all:
                purge_all_history = True
            pending_hist[cid] = new_hist
            pending_active[cid] = RegisteredFreeExposure(
                view=view,
                robot_capsules=norm_robot_caps,
                cal_sig=cal_sig,
                content_sig=content_sig,
            )

        if purge_all_history:
            for other_cid in list(self._free_history_by_cam.keys()):
                if other_cid not in step_invalidations:
                    step_invalidations[other_cid] = "scene_change_detected"
            self._free_history_by_cam.clear()
            for cid, exp in pending_active.items():
                self._active_exposures[cid] = exp
        else:
            for cid, new_h in pending_hist.items():
                if new_h:
                    self._free_history_by_cam[cid] = new_h
                else:
                    self._free_history_by_cam.pop(cid, None)
            for cid, exp in pending_active.items():
                self._active_exposures[cid] = exp
            # Prune expired entries on non-changed cameras sharing the same sensor clock
            clock_now_ns: dict[str, int] = {}
            for view in views:
                if view.sensor_clock_id and view.observation_ns is not None:
                    clk = str(view.sensor_clock_id)
                    ts = int(view.observation_ns)
                    if clk not in clock_now_ns or ts > clock_now_ns[clk]:
                        clock_now_ns[clk] = ts
            for cid in list(self._free_history_by_cam.keys()):
                kept_h: list[RegisteredFreeExposure] = []
                for entry in self._free_history_by_cam[cid]:
                    clk_e = entry.view.sensor_clock_id
                    ts_e = entry.view.observation_ns
                    if clk_e in clock_now_ns and ts_e is not None:
                        age = clock_now_ns[clk_e] - int(ts_e)
                        if age <= 0 or age > DEFAULT_MAX_HISTORY_AGE_NS:
                            continue
                    kept_h.append(entry)
                if kept_h:
                    self._free_history_by_cam[cid] = tuple(kept_h)
                else:
                    self._free_history_by_cam.pop(cid, None)
                    if cid not in step_invalidations:
                        step_invalidations[cid] = "history_expired"
        self._history_invalidations = step_invalidations

        # 2. Carve stale previously-occupied voxels (across ALL retained cameras) that are positively
        #    observed_free along any changed/new camera's calibrated rays!
        if carve_free_space and changed_views and self._cam_voxels:
            for cid in list(self._cam_voxels.keys()):
                ckeys, cxyz = self._cam_voxels[cid]
                if len(cxyz) == 0:
                    continue
                carved = _classify_probes_observed_free(cxyz, changed_views, ray_free_margin_m=carve_margin_m)
                if np.any(carved):
                    self._carved_voxels_total += int(np.sum(carved))
                    keep = ~carved
                    self._cam_voxels[cid] = (ckeys[keep], cxyz[keep])

        # 3. Backproject ONLY changed views and update their per-camera voxel tables
        for view in changed_views:
            cid = view.camera_id
            self._views_by_cam[cid] = view
            self._view_signatures[cid] = new_sigs[cid]
            eff_st = max(int(stride), int(math.ceil(math.sqrt((view.height * view.width) / 26000.0))))
            pw, _ = _backproject_view_points(view, stride=eff_st)
            if norm_robot_caps and len(pw) > 0:
                rcap_pad = robot_capsule_pad_m(self.voxel_size_m)
                in_rcap = mask_points_in_world_capsules(pw, norm_robot_caps, pad_m=rcap_pad)
                if np.any(in_rcap):
                    robot_cap_filtered += int(np.sum(in_rcap))
                    pw = pw[~in_rcap]
            if len(pw):
                ijk = np.floor(pw * inv_v).astype(np.int32)
                keys = _pack_voxel_keys(ijk)
                uniq_keys, first_idx = np.unique(keys, return_index=True)
                uniq_xyz = pw[first_idx]
                old_keys = self._cam_voxels[cid][0] if cid in self._cam_voxels else np.empty(0, dtype=np.int64)
                old_owned = self._camera_owned_keys.get(cid, {})
                observed_masks = view.robot_surface_masks or {}
                new_owned = {}
                if observed_masks:
                    # A foreign foreground return in the same 3D cell vetoes ownership,
                    # including a thin surface between occupancy subsampling pixels.
                    full_pts, _, rc, _ = _backproject_view_points_with_rc(view, stride=1)
                    full_keys = _pack_voxel_keys(np.floor(full_pts * inv_v).astype(np.int32))
                    ys, xs = rc.T
                    coverage = np.zeros(len(full_keys), dtype=np.uint16)
                    for mask in observed_masks.values():
                        coverage += mask[ys, xs]
                for owner in old_owned.keys() | observed_masks.keys():
                    previous = np.intersect1d(old_owned.get(owner, np.empty(0, dtype=np.int64)), old_keys)
                    current = np.empty(0, dtype=np.int64)
                    if owner in observed_masks:
                        unowned_sample = (coverage != 1) | ~observed_masks[owner][ys, xs]
                        current = np.setdiff1d(uniq_keys, full_keys[unowned_sample])
                    # Keep historical ownership only while every retained contributor agrees.
                    prior_other = np.setdiff1d(old_keys, previous, assume_unique=True)
                    now_other = np.setdiff1d(uniq_keys, current, assume_unique=True)
                    owned = np.union1d(np.setdiff1d(previous, now_other), np.setdiff1d(current, prior_other))
                    if owned.size:
                        new_owned[owner] = owned.astype(np.int64)
                self._camera_owned_keys[cid] = new_owned
                prev_pair = self._cam_voxels.get(cid)
                if prev_pair is not None and len(prev_pair[0]) > 0:
                    all_k = np.concatenate([uniq_keys, prev_pair[0]])
                    all_x = np.vstack([uniq_xyz, prev_pair[1]])
                    mk, mi = np.unique(all_k, return_index=True)
                    self._cam_voxels[cid] = (mk, all_x[mi])
                else:
                    self._cam_voxels[cid] = (uniq_keys, uniq_xyz)
            elif cid not in self._cam_voxels:
                self._cam_voxels[cid] = (np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64))

        return self._commit_merged_snapshot(
            norm_robot_caps=norm_robot_caps,
            caps_sig=caps_sig,
            robot_cap_filtered=robot_cap_filtered,
        )

    def integrate_region_points(
        self,
        region_id: str,
        pts_world: np.ndarray,
        *,
        views: Sequence[CalibratedViewAdapter] = (),
        carve_region: bool = True,
        replace: bool = False,
        carve_margin_m: float = 0.020,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    ) -> tuple[int, int]:
        """Persist non-robot interior voxels for a registered receptacle without disturbing outside space.

        Voxels are stored under ``__region__:<region_id>`` so subsequent retracted fixed-camera frames
        that are occluded by tall rims preserve them, while any newer camera that directly observes
        the cavity empty automatically carves stale voxels free. Returns ``(field_version, region_voxel_count)``.
        """
        rkey = f"__region__:{str(region_id)}"
        norm_robot_caps = normalize_world_capsules(robot_link_capsules_world)
        if norm_robot_caps:
            cap_arr = np.array(
                [[*c.p0_local_m, *c.p1_local_m, c.radius_m] for c in norm_robot_caps],
                dtype=np.float64,
            )
            caps_sig = hashlib.blake2b(cap_arr.tobytes(), digest_size=16).digest()
            eff_robot_caps = norm_robot_caps
        else:
            caps_sig = self._last_capsules_sig
            eff_robot_caps = self._last_robot_link_capsules

        robot_cap_filtered = 0
        if replace:
            self._cam_voxels.pop(rkey, None)
        elif carve_region and views and rkey in self._cam_voxels:
            ckeys, cxyz = self._cam_voxels[rkey]
            if len(cxyz) > 0:
                carved = _classify_probes_observed_free(cxyz, views, ray_free_margin_m=carve_margin_m)
                if np.any(carved):
                    self._carved_voxels_total += int(np.sum(carved))
                    keep = ~carved
                    self._cam_voxels[rkey] = (ckeys[keep], cxyz[keep])

        pw = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3) if len(pts_world) else np.empty((0, 3), dtype=np.float64)
        if eff_robot_caps and len(pw) > 0:
            in_rcap = mask_points_in_world_capsules(pw, eff_robot_caps, pad_m=robot_capsule_pad_m(self.voxel_size_m))
            if np.any(in_rcap):
                robot_cap_filtered += int(np.sum(in_rcap))
                pw = pw[~in_rcap]

        inv_v = 1.0 / self.voxel_size_m
        if len(pw) > 0:
            ijk = np.floor(pw * inv_v).astype(np.int32)
            keys = _pack_voxel_keys(ijk)
            uniq_keys, first_idx = np.unique(keys, return_index=True)
            uniq_xyz = pw[first_idx]
            prev_pair = self._cam_voxels.get(rkey)
            if prev_pair is not None and len(prev_pair[0]) > 0:
                all_k = np.concatenate([uniq_keys, prev_pair[0]])
                all_x = np.vstack([uniq_xyz, prev_pair[1]])
                mk, mi = np.unique(all_k, return_index=True)
                self._cam_voxels[rkey] = (mk, all_x[mi])
            else:
                self._cam_voxels[rkey] = (uniq_keys, uniq_xyz)
        elif rkey not in self._cam_voxels:
            self._cam_voxels[rkey] = (np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64))

        reg_cnt = int(len(self._cam_voxels[rkey][0]))
        ver = self._commit_merged_snapshot(
            norm_robot_caps=eff_robot_caps,
            caps_sig=caps_sig,
            robot_cap_filtered=robot_cap_filtered,
        )
        return ver, reg_cnt

    def clear_region_voxels(self, region_id: str) -> int:
        """Remove persisted interior voxels for ``region_id`` and commit a new field version if changed."""
        rkey = f"__region__:{str(region_id)}"
        if rkey not in self._cam_voxels:
            return self._version
        self._cam_voxels.pop(rkey, None)
        return self._commit_merged_snapshot(
            norm_robot_caps=self._last_robot_link_capsules,
            caps_sig=self._last_capsules_sig,
            robot_cap_filtered=0,
        )

    def _commit_merged_snapshot(
        self,
        *,
        norm_robot_caps: tuple[Capsule3D, ...],
        caps_sig: bytes,
        robot_cap_filtered: int,
    ) -> int:
        # 4. Merge active per-camera & per-region voxel tables into the immutable version snapshot
        nonempty = [pair for pair in self._cam_voxels.values() if len(pair[0]) > 0]
        if not nonempty:
            merged_keys = np.empty((0,), dtype=np.int64)
            merged_xyz = np.empty((0, 3), dtype=np.float64)
        elif len(nonempty) == 1:
            merged_keys, merged_xyz = nonempty[0][0].copy(), nonempty[0][1].copy()
        else:
            all_keys = np.concatenate([p[0] for p in nonempty])
            all_xyz = np.vstack([p[1] for p in nonempty])
            merged_keys, merged_idx = np.unique(all_keys, return_index=True)
            merged_xyz = all_xyz[merged_idx]

        if len(merged_keys) > self.max_voxels:
            pick = np.linspace(0, len(merged_keys) - 1, self.max_voxels, dtype=np.int64)
            merged_keys = merged_keys[pick]
            merged_xyz = merged_xyz[pick]

        if norm_robot_caps and len(merged_xyz) > 0:
            in_rcap_m = mask_points_in_world_capsules(
                merged_xyz, norm_robot_caps, pad_m=robot_capsule_pad_m(self.voxel_size_m)
            )
            if np.any(in_rcap_m):
                robot_cap_filtered += int(np.sum(in_rcap_m))
                merged_keys = merged_keys[~in_rcap_m]
                merged_xyz = merged_xyz[~in_rcap_m]

        # 5. Fast O(N) two-grid coarse isolated-voxel denoising (~0.3 ms for 10k voxels):
        merged_keys, merged_xyz, denoised_count = _denoise_isolated_voxels(
            merged_keys,
            merged_xyz,
            voxel_size_m=self.voxel_size_m,
            min_voxel_neighbors=self.min_voxel_neighbors,
            denoise_radius_m=self.denoise_radius_m,
        )
        self._denoised_voxels_total += denoised_count

        scoped_keys = {}
        scopes = set().union(*(owners.keys() for owners in self._camera_owned_keys.values()))
        for owner in scopes:
            candidates = []
            other = []
            for cid, (keys, _) in self._cam_voxels.items():
                marked = self._camera_owned_keys.get(cid, {}).get(owner, np.empty(0, dtype=np.int64))
                candidates.append(np.intersect1d(keys, marked))
                other.append(np.setdiff1d(keys, marked))
            owned = np.setdiff1d(np.concatenate(candidates), np.concatenate(other))
            if owned.size:
                scoped_keys[owner] = np.intersect1d(merged_keys, owned).astype(np.int64)
                scoped_keys[owner].setflags(write=False)
        merged_keys.setflags(write=False)
        merged_xyz.setflags(write=False)

        with self._snap_lock:
            prev_snap = self._snapshots.get(self._version)
            prev_evk = prev_snap.entity_voxel_keys if prev_snap is not None else None
            prev_esp = prev_snap.entity_surface_pts if prev_snap is not None else None

        ent_keys_snap = build_voronoi_entity_voxel_keys(
            merged_keys,
            merged_xyz,
            self._entity_surface_pts,
            self._entity_voxel_keys,
            voxel_size_m=self.voxel_size_m,
            prev_entity_voxel_keys=prev_evk,
            prev_entity_surface_pts=prev_esp,
        )
        ent_pts_snap = MappingProxyType(dict(self._entity_surface_pts))

        with self._snap_lock:
            self._voxel_keys = merged_keys
            self._voxel_xyz = merged_xyz
            self._tree = None
            self._last_capsules_sig = caps_sig
            self._last_robot_link_capsules = norm_robot_caps
            self._version += 1
            self._rebuild_count += 1
            ver = self._version
            snap = _ClearanceFieldSnapshot(
                version=ver,
                voxel_keys=merged_keys,
                owner_voxel_keys=MappingProxyType(scoped_keys),
                entity_voxel_keys=MappingProxyType(ent_keys_snap),
                entity_surface_pts=ent_pts_snap,
                voxel_xyz=merged_xyz,
                views_by_cam=MappingProxyType(dict(self._views_by_cam)),
                denoised_isolated_voxel_count=denoised_count,
                robot_link_capsules_world=norm_robot_caps,
                robot_capsule_filtered_points=robot_cap_filtered,
                free_history_by_cam=MappingProxyType(
                    {
                        cid: tuple(entry.view for entry in entries)
                        for cid, entries in self._free_history_by_cam.items()
                        if entries
                    }
                ),
                history_invalidations=MappingProxyType(dict(self._history_invalidations)),
            )
            self._publish_snapshot(snap)
        return ver

    def _publish_snapshot(self, snap: _ClearanceFieldSnapshot) -> None:
        """Publish and trim under _snap_lock."""
        ver = snap.version
        self._snapshots[ver] = snap
        self._snapshot_order.append(ver)
        while len(self._snapshots) > self.max_retained_versions and self._snapshot_order:
            evict_idx = None
            for idx, cand_v in enumerate(self._snapshot_order):
                if cand_v != ver and cand_v not in self._pinned_versions:
                    evict_idx = idx
                    break
            if evict_idx is None:
                break
            old_v = self._snapshot_order[evict_idx]
            del self._snapshot_order[evict_idx]
            self._snapshots.pop(old_v, None)
            self._trees_by_version.pop(old_v, None)

    def _get_tree_for_snapshot(self, snap: _ClearanceFieldSnapshot) -> cKDTree | None:
        if len(snap.voxel_xyz) == 0:
            return None
        with self._snap_lock:
            tree = self._trees_by_version.get(snap.version)
        if tree is None:
            # Sliding-midpoint KD-tree (`balanced_tree=False`) avoids degenerate planar splits on
            # tabletop scenes and runs 5-12x faster on bounded-distance queries.
            tree = cKDTree(snap.voxel_xyz, balanced_tree=False, compact_nodes=False, leafsize=24)
            with self._snap_lock:
                if snap.version in self._snapshots:
                    self._trees_by_version[snap.version] = tree
                if snap.version == self._version:
                    self._tree = tree
        return tree

    def _get_tree(self) -> cKDTree | None:
        with self._snap_lock:
            snap = self._snapshots.get(self._version)
        if snap is not None:
            return self._get_tree_for_snapshot(snap)
        if len(self._voxel_xyz) == 0:
            return None
        if self._tree is None:
            self._tree = cKDTree(self._voxel_xyz, balanced_tree=False, compact_nodes=False, leafsize=24)
        return self._tree

    def check_swept_clearance(
        self,
        waypoints: Sequence[np.ndarray | Sequence[float]],
        tool_capsule: Capsule3D | Sequence[Capsule3D],
        held_obb: OrientedBox3D | None = None,
        *,
        cursor: Any | None = None,
        field_version: int | None = None,
        surface_owner: tuple[str, str] | None = None,
        step_m: float = 0.010,
        safety_margin_m: float = 0.008,
        exclude_entity_ids: Sequence[str] = (),
        held_entity_ids: Sequence[str] = (),
        held_exclusion_radius_m: float | None = None,
        exclude_initial_held_volume: bool = True,
        exclude_initial_tool_volume: bool = False,
        held_obb_frame: str = "tool",
        entity_states_3d: Mapping[str, ObjectState3D] | None = None,
        relation_edges: Sequence[Any] | None = None,
        views_override: Sequence[CalibratedViewAdapter] | None = None,
        unknown_policy: str = "conservative",
        min_observed_free_ratio: float = 0.85,
        ray_free_margin_m: float = 0.012,
        exclude_support_plane_m: float | None = None,
        support_plane_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        region_free_memories: Sequence[Mapping[str, Any]] | None = None,
        exclude_goal_radius_m: float = 0.0,
        exclude_target_xyz_m: Sequence[float] | None = None,
        free_history_override: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None = None,
        history_invalidations_override: Mapping[str, str] | None = None,
        proposed_payload_entity_id: str | None = None,
        entity_voxel_keys_override: Mapping[str, np.ndarray] | None = None,
        probe_effector_context: Mapping[str, Any] | None = None,
        contact_candidate_context: Mapping[str, Any] | None = None,
    ) -> SweptCollisionVerdict:
        """Evaluate tri-state 3D swept collision & clearance along ``waypoints`` (tool-local ``tool_capsule``, tool/world ``held_obb``)."""
        t0 = time.perf_counter()
        if unknown_policy not in UNKNOWN_POLICIES:
            raise ValueError(f"Invalid unknown_policy {unknown_policy!r}; expected one of {sorted(UNKNOWN_POLICIES)}")
        if not (0.0 < float(min_observed_free_ratio) <= 1.0):
            raise ValueError(
                "min_observed_free_ratio must be in (0.0, 1.0]; a zero threshold would disable the "
                f"observed-free evidence gate, got {min_observed_free_ratio!r}"
            )
        if held_obb_frame not in HELD_OBB_FRAMES:
            raise ValueError(f"Invalid held_obb_frame {held_obb_frame!r}; expected one of {sorted(HELD_OBB_FRAMES)}")
        if not waypoints and contact_candidate_context is None:
            raise ValueError("At least one waypoint is required")

        capsules = (tool_capsule,) if isinstance(tool_capsule, Capsule3D) else tuple(tool_capsule)
        if not capsules:
            raise ValueError("At least one Capsule3D is required")
        if waypoints:
            waypoints_pos_only = all(np.asarray(wp).shape == (3,) for wp in waypoints)
            wps = [_normalize_waypoint_se3(wp) for wp in waypoints]
        elif contact_candidate_context is not None and isinstance(contact_candidate_context.get("candidate_record"), Mapping):
            cr_w = contact_candidate_context["candidate_record"]
            waypoints_pos_only = False
            wps = [_normalize_waypoint_se3(cr_w["pregrasp_pose_4x4"]), _normalize_waypoint_se3(cr_w["grasp_pose_4x4"])]
        else:
            waypoints_pos_only = False
            wps = []

        with self._snap_lock:
            if field_version is not None:
                snap = self._snapshots.get(int(field_version))
                if snap is None:
                    raise KeyError(f"Clearance field version {field_version!r} is not retained")
            else:
                snap = self._snapshots.get(self._version)

        if snap is not None:
            resolved_version = int(snap.version)
            occ_xyz = snap.voxel_xyz
            tree = self._get_tree_for_snapshot(snap)
            active_views = list(views_override) if views_override is not None else list(snap.views_by_cam.values())
            active_free_history = (
                free_history_override if free_history_override is not None else snap.free_history_by_cam
            )
            active_hist_inv = (
                history_invalidations_override
                if history_invalidations_override is not None
                else snap.history_invalidations
            )
        else:
            resolved_version = int(self._version)
            occ_xyz = self._voxel_xyz
            tree = self._get_tree()
            active_views = list(views_override) if views_override is not None else list(self._views_by_cam.values())
            active_free_history = free_history_override if free_history_override is not None else MappingProxyType({})
            active_hist_inv = (
                history_invalidations_override if history_invalidations_override is not None else MappingProxyType({})
            )

        cap_spines = [c.spine_samples_local(step_m=max(step_m, 0.012)) for c in capsules]
        cap_radii = [c.radius_m for c in capsules]
        cap_probes_local = np.vstack([c.shell_probes_local(step_m=max(step_m * 2.0, 0.025)) for c in capsules])

        held_half_ext = 0.5 * held_obb.extents_array() if held_obb is not None else None
        held_bound_r = float(np.linalg.norm(held_half_ext)) if held_half_ext is not None else 0.0
        held_obb_local_offset_m: float | None = None
        held_obb_frame_warning: str | None = None
        if held_obb is not None and held_half_ext is not None:
            if held_obb_frame == "world":
                T0_ref = wps[0] if wps else np.eye(4, dtype=np.float64)
                R0_ref = T0_ref[:3, :3]
                t0_ref = T0_ref[:3, 3]
                held_c_local: np.ndarray | None = R0_ref.T @ (held_obb.center_array() - t0_ref)
                held_R_local: np.ndarray | None = R0_ref.T @ held_obb.rotation_matrix()
                held_probes_local = _obb_local_probes_from_parts(held_c_local, held_R_local, held_half_ext)
            else:
                held_c_local = held_obb.center_array()
                held_R_local = held_obb.rotation_matrix()
                held_probes_local = _obb_local_probes(held_obb)
            held_obb_local_offset_m = float(np.linalg.norm(held_c_local))
            if held_obb_local_offset_m > 0.5:
                if held_obb_frame == "tool":
                    held_obb_frame_warning = (
                        f"held_obb center offset {held_obb_local_offset_m:.3f}m exceeds 0.5m in 'tool' frame; "
                        "pass held_obb_frame='world' if supplying a world-frame ObjectState3D.obb"
                    )
                else:
                    held_obb_frame_warning = (
                        f"world-frame held_obb center is {held_obb_local_offset_m:.3f}m away from waypoints[0]"
                    )
        else:
            held_c_local = None
            held_R_local = None
            held_probes_local = np.zeros((0, 3), dtype=np.float64)
        all_probes_local = np.vstack([cap_probes_local, held_probes_local]) if len(held_probes_local) else cap_probes_local

        # Build held-object & caller-excluded self-volume filters (applied at initial pose T0 + named entities).
        # Caller-supplied `exclude_entity_ids` MUST NEVER disable an unconfirmed `proposed_payload_entity_id`
        # dual-hypothesis probe or carve foreign voxels inside an entity's OBB!
        confirmed_held_ids = tuple(dict.fromkeys(str(e) for e in held_entity_ids))
        bound_cand_eid = (
            str(contact_candidate_context.get("target_entity_id") or "")
            if contact_candidate_context is not None
            else ""
        )
        caller_exclude_ids = tuple(
            dict.fromkeys(
                str(e) for e in exclude_entity_ids if str(e) not in confirmed_held_ids and str(e) != bound_cand_eid
            )
        )
        all_exclude_ids = tuple(dict.fromkeys([*confirmed_held_ids, *caller_exclude_ids]))
        prop_eid = str(proposed_payload_entity_id).strip() if proposed_payload_entity_id else ""
        unconfirmed_probe_active = bool(prop_eid and prop_eid not in confirmed_held_ids)
        evk_snap = (
            entity_voxel_keys_override
            if entity_voxel_keys_override is not None
            else (snap.entity_voxel_keys if snap is not None else None)
        )
        occ_keys_raw = snap.voxel_keys if snap is not None else np.empty((0,), dtype=np.int64)
        use_exact_caller_keys = bool(evk_snap) and len(occ_keys_raw) == len(occ_xyz)
        excl_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        excl_spheres: list[tuple[np.ndarray, float]] = []
        excl_tool_capsules: list[tuple[np.ndarray, np.ndarray, float]] = []
        caller_excl_key_chunks: list[np.ndarray] = []
        matched_held_state = False

        if confirmed_held_ids and entity_states_3d:
            for eid in confirmed_held_ids:
                st = entity_states_3d.get(eid)
                if st is None:
                    continue
                matched_held_state = True
                half_pad = 0.5 * st.obb.extents_array() + self.voxel_size_m + 0.006
                excl_obbs.append((st.obb.center_array(), st.obb.rotation_matrix(), half_pad))

        if caller_exclude_ids and not unconfirmed_probe_active:
            if use_exact_caller_keys and evk_snap is not None:
                # Exact measured voxel-key ownership only — zero OBB carving of foreign occupancy inside concave OBBs!
                for eid in caller_exclude_ids:
                    ek = evk_snap.get(eid)
                    if ek is not None and len(ek) > 0:
                        caller_excl_key_chunks.append(np.asarray(ek, dtype=np.int64))
            elif entity_states_3d:
                for eid in caller_exclude_ids:
                    st = entity_states_3d.get(eid)
                    if st is None:
                        continue
                    half_pad = 0.5 * st.obb.extents_array() + self.voxel_size_m + 0.006
                    excl_obbs.append((st.obb.center_array(), st.obb.rotation_matrix(), half_pad))

        # Exclude voxels belonging to the carried `held_obb` itself at initial pose T0 = waypoints[0],
        # AND spatially exclude any re-clustered entity overlapping the rigidly transformed `held_obb` at T0
        # regardless of auto-cluster ID churn across move_base / ingest_frames (es-7vr)!
        # NEVER carve OBBs for an unconfirmed `proposed_payload_entity_id` probe (zero OBB carving!).
        spatial_excl_ids: list[str] = []
        if (
            not unconfirmed_probe_active
            and held_obb is not None
            and exclude_initial_held_volume
            and held_half_ext is not None
            and held_c_local is not None
            and held_R_local is not None
        ):
            T0_init = wps[0]
            c0_w = T0_init[:3, :3] @ held_c_local + T0_init[:3, 3]
            R0_w = T0_init[:3, :3] @ held_R_local
            h0_pad = held_half_ext + self.voxel_size_m + 0.012
            excl_obbs.append((c0_w, R0_w, h0_pad))
            if entity_states_3d:
                held_ext_full = 2.0 * held_half_ext
                held_max_ext = float(np.max(held_ext_full))
                held_vol = float(np.prod(np.maximum(held_ext_full, 0.01)))
                ov_pad = max(0.018, self.voxel_size_m + 0.012)
                h0_ov = held_half_ext + ov_pad
                for eid_s, st_s in entity_states_3d.items():
                    if eid_s in all_exclude_ids:
                        continue
                    st_ext = st_s.obb.extents_array()
                    # Never exclude large static furniture/shelves/tables touching the held item
                    if float(np.max(st_ext)) > max(0.35, 1.8 * held_max_ext):
                        continue
                    if float(np.prod(np.maximum(st_ext, 0.01))) > max(0.030, 4.5 * held_vol):
                        continue
                    sc = st_s.obb.center_array()
                    sR = st_s.obb.rotation_matrix()
                    sh = 0.5 * st_ext
                    # Test OBB center + 8 corners against rigidly transformed held_obb at T0
                    c_sdf = float(_box_sdf_points(sc.reshape(1, 3), c0_w, R0_w, h0_ov)[0])
                    if c_sdf <= 0.015:
                        overlaps = True
                    else:
                        corners_loc = np.array(
                            [[sx * sh[0], sy * sh[1], sz * sh[2]] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                            dtype=np.float64,
                        )
                        sample_pts = np.vstack([sc.reshape(1, 3), corners_loc @ sR.T + sc[None, :]])
                        sdfs = _box_sdf_points(sample_pts, c0_w, R0_w, h0_ov)
                        overlaps = float(np.mean(sdfs <= 1e-6)) >= 0.40
                    if overlaps:
                        spatial_excl_ids.append(str(eid_s))
                        excl_obbs.append((sc, sR, sh + self.voxel_size_m + 0.008))

        # Opt-in: exclude voxels belonging to the robot's own tool capsule(s) at initial pose T0 = waypoints[0]
        T0_init = wps[0] if wps else np.eye(4, dtype=np.float64)
        R0_t, p0_t = T0_init[:3, :3], T0_init[:3, 3]
        start_tool_capsules: list[tuple[np.ndarray, np.ndarray, float]] = []
        if wps:
            for cap in capsules:
                a0_w = R0_t @ np.asarray(cap.p0_local_m, dtype=np.float64) + p0_t
                a1_w = R0_t @ np.asarray(cap.p1_local_m, dtype=np.float64) + p0_t
                r_self_pad = float(cap.radius_m) + max(0.022, self.voxel_size_m + 0.014)
                start_tool_capsules.append((a0_w, a1_w, r_self_pad))
                if exclude_initial_tool_volume:
                    r_pad = float(cap.radius_m) + self.voxel_size_m + 0.008
                    excl_tool_capsules.append((a0_w, a1_w, r_pad))

        if wps and not unconfirmed_probe_active and held_exclusion_radius_m is not None and float(held_exclusion_radius_m) > 0.0:
            excl_spheres.append((wps[0][:3, 3].copy(), float(held_exclusion_radius_m)))
        elif wps and not unconfirmed_probe_active and confirmed_held_ids and held_obb is None and not matched_held_state:
            # Fallback local held-volume sphere around TCP at T0 when held entity is not in entity_states_3d
            excl_spheres.append((wps[0][:3, 3].copy(), max(0.065, max(cap_radii) + 0.040)))

        # If caller supplied held_entity_ids without held_obb and ID churn hid the named entity,
        # also exclude compact auto-clusters centered inside the T0 held sphere.
        if not unconfirmed_probe_active and exclude_initial_held_volume and excl_spheres and held_obb is None and entity_states_3d:
            for eid_s, st_s in entity_states_3d.items():
                if eid_s in all_exclude_ids or eid_s in spatial_excl_ids:
                    continue
                is_auto = (eid_s.startswith("obj_") and eid_s[4:].isdigit()) or (eid_s.startswith("res_") and eid_s[4:].isdigit())
                if not is_auto:
                    continue
                st_ext = st_s.obb.extents_array()
                if float(np.max(st_ext)) > 0.30:
                    continue
                sc = st_s.obb.center_array()
                if any(float(np.linalg.norm(sc - cs)) <= max(rs, 0.09) for cs, rs in excl_spheres):
                    spatial_excl_ids.append(str(eid_s))
                    excl_obbs.append((sc, st_s.obb.rotation_matrix(), 0.5 * st_ext + self.voxel_size_m + 0.008))

        effective_exclude_ids = tuple(dict.fromkeys([*all_exclude_ids, *spatial_excl_ids]))

        def _mask_in_held_excluded_volumes(pts_w: np.ndarray) -> np.ndarray:
            if len(pts_w) == 0 or (not excl_obbs and not excl_spheres):
                return np.zeros((len(pts_w),), dtype=bool)
            hit = np.zeros((len(pts_w),), dtype=bool)
            for c_e, R_e, h_e in excl_obbs:
                hit |= _box_sdf_points(pts_w, c_e, R_e, h_e) <= 1e-6
            for c_s, r_s in excl_spheres:
                hit |= np.sum((pts_w - c_s[None, :]) ** 2, axis=1) <= (r_s * r_s)
            return hit

        def _mask_in_tool_excluded_volumes(pts_w: np.ndarray) -> np.ndarray:
            if len(pts_w) == 0 or not excl_tool_capsules:
                return np.zeros((len(pts_w),), dtype=bool)
            hit = np.zeros((len(pts_w),), dtype=bool)
            for a_w, b_w, r_pad in excl_tool_capsules:
                hit |= _capsule_sdf_points(pts_w, a_w, b_w, r_pad) <= 1e-6
            return hit

        def _mask_in_start_tool_volume(pts_w: np.ndarray) -> np.ndarray:
            if len(pts_w) == 0 or not start_tool_capsules:
                return np.zeros((len(pts_w),), dtype=bool)
            hit = np.zeros((len(pts_w),), dtype=bool)
            for a_w, b_w, r_pad in start_tool_capsules:
                hit |= _capsule_sdf_points(pts_w, a_w, b_w, r_pad) <= 1e-6
            return hit

        excluded_held_voxels = 0
        excluded_tool_voxels = 0
        excluded_support_voxels = 0
        excluded_robot_capsule_voxels = 0
        excluded_goal_voxels = 0
        goal_ref_xyz, goal_excl_r, goal_excl_ids = _resolve_swept_goal_exclusion(
            wps[-1][:3, 3] if wps else np.zeros(3, dtype=np.float64),
            exclude_goal_radius_m=exclude_goal_radius_m,
            exclude_target_xyz_m=exclude_target_xyz_m,
            entity_states_3d=entity_states_3d,
        )
        active_robot_caps = normalize_world_capsules(robot_link_capsules_world)
        snap_robot_caps = snap.robot_link_capsules_world if snap is not None else ()
        if snap_robot_caps:
            active_robot_caps = tuple(dict.fromkeys([*active_robot_caps, *snap_robot_caps]))
        # Capsules already filtered at snapshot commit time with identical `robot_capsule_pad_m`
        # need not be re-evaluated (avoids redundant KD-tree rebuilds on steady queries).
        snap_caps_set = set(snap_robot_caps)
        extra_robot_caps = tuple(c for c in active_robot_caps if c not in snap_caps_set)
        support_z_cutoff: float | None = None
        if exclude_support_plane_m is not None:
            ex_sup_m = float(exclude_support_plane_m)
            if not math.isfinite(ex_sup_m) or ex_sup_m < 0.0:
                raise ValueError("exclude_support_plane_m must be finite and non-negative")
            eff_support_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
            support_z_cutoff = eff_support_z + ex_sup_m

        owner_keys = (snap.owner_voxel_keys or {}).get(surface_owner) if snap is not None else None
        excluded_measured_self_voxels = 0
        in_held = _mask_in_held_excluded_volumes(occ_xyz) if len(occ_xyz) > 0 else np.zeros((0,), dtype=bool)
        if caller_excl_key_chunks and len(occ_keys_raw) == len(occ_xyz) and len(occ_xyz) > 0:
            caller_excl_keys = np.unique(np.concatenate(caller_excl_key_chunks)).astype(np.int64)
            in_held = in_held | np.isin(occ_keys_raw, caller_excl_keys, assume_unique=True)
        in_tool = _mask_in_tool_excluded_volumes(occ_xyz) if len(occ_xyz) > 0 else np.zeros((0,), dtype=bool)
        in_rcap = (
            mask_points_in_world_capsules(
                occ_xyz,
                extra_robot_caps,
                pad_m=robot_capsule_pad_m(self.voxel_size_m),
            )
            if (extra_robot_caps and len(occ_xyz) > 0)
            else np.zeros((len(occ_xyz),), dtype=bool)
        )
        in_goal = (
            (np.sum((occ_xyz - goal_ref_xyz[None, :]) ** 2, axis=1) <= (goal_excl_r * goal_excl_r))
            if (goal_excl_r > 0.0 and len(occ_xyz) > 0)
            else np.zeros((len(occ_xyz),), dtype=bool)
        )
        in_owned = (
            np.isin(occ_keys_raw, owner_keys, assume_unique=True)
            if (owner_keys is not None and len(occ_keys_raw) == len(occ_xyz) and len(occ_xyz) > 0)
            else np.zeros((len(occ_xyz),), dtype=bool)
        )
        # Dual-hypothesis pre-confirmation probe when caller proposes an unconfirmed payload entity.
        if unconfirmed_probe_active and len(occ_keys_raw) == len(occ_xyz):
            probe_verdict = dispatch_dual_hypothesis_probe(
                proposed_payload_entity_id=prop_eid, wps=wps, step_m=step_m, capsules=capsules, cap_radii=cap_radii,
                held_c_local=held_c_local, held_bound_r=held_bound_r, occ_keys_raw=occ_keys_raw, occ_xyz=occ_xyz,
                in_ex_pre_sup=(in_held | in_tool | in_rcap | in_owned),
                entity_states_3d=entity_states_3d, entity_voxel_keys=evk_snap,
                cap_spines=cap_spines, cap_probes_local=cap_probes_local, held_probes_local=held_probes_local,
                held_R_local=held_R_local, held_half_ext=held_half_ext, safety_margin_m=float(safety_margin_m),
                voxel_size_m=self.voxel_size_m, unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio, ray_free_margin_m=ray_free_margin_m,
                active_views=active_views, start_tool_mask_fn=_mask_in_start_tool_volume if start_tool_capsules else None,
                active_robot_caps=active_robot_caps, robot_cap_pad=robot_capsule_pad_m(self.voxel_size_m),
                robot_confirmed_globally=bool(np.any(in_rcap) or (snap is not None and snap.robot_capsule_filtered_points > 0)),
                support_z_cutoff=support_z_cutoff, support_plane_z_m=support_plane_z_m,
                region_free_memories=region_free_memories, active_free_history=active_free_history,
                cursor=cursor, latency_fn=lambda: (time.perf_counter() - t0) * 1000.0,
                probe_effector_context=probe_effector_context,
                entity_surface_pts=(snap.entity_surface_pts if snap is not None else None),
            )
            if probe_verdict is not None:
                return probe_verdict

        if contact_candidate_context is not None:
            in_sup_cc = (occ_xyz[:, 2] <= support_z_cutoff) if (support_z_cutoff is not None and len(occ_xyz) > 0) else np.zeros((len(occ_xyz),), dtype=bool)
            return dispatch_candidate_bound_terminal_clearance(
                payload_local=(held_c_local, held_R_local, held_half_ext, held_probes_local) if held_obb is not None else None,
                contact_candidate_context=contact_candidate_context, wps=wps, waypoints_pos_only=waypoints_pos_only,
                step_m=step_m, capsules=capsules, cap_radii=cap_radii, cap_spines=cap_spines, cap_probes_local=cap_probes_local,
                occ_keys_raw=occ_keys_raw, occ_xyz_raw=occ_xyz, in_ex_non_target=(in_held | in_tool | in_rcap | in_owned | in_sup_cc),
                entity_states_3d=entity_states_3d, entity_voxel_keys=evk_snap,
                relation_edges=relation_edges,
                entity_surface_pts=(snap.entity_surface_pts if snap is not None else None),
                safety_margin_m=float(safety_margin_m), voxel_size_m=self.voxel_size_m, unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio, ray_free_margin_m=ray_free_margin_m, active_views=active_views,
                start_tool_mask_fn=(_mask_in_start_tool_volume if start_tool_capsules else None), active_robot_caps=active_robot_caps,
                robot_confirmed_globally=bool(np.any(in_rcap) or (snap is not None and snap.robot_capsule_filtered_points > 0)),
                support_z_cutoff=support_z_cutoff, support_plane_z_m=support_plane_z_m, region_free_memories=region_free_memories,
                active_free_history=active_free_history, active_hist_inv=active_hist_inv, cursor=cursor, resolved_version=resolved_version, t0=t0,
            )

        if (owner_keys is not None or excl_obbs or excl_spheres or caller_excl_key_chunks or excl_tool_capsules or extra_robot_caps or support_z_cutoff is not None or goal_excl_r > 0.0) and len(occ_xyz) > 0:
            in_support = (
                (occ_xyz[:, 2] <= support_z_cutoff)
                if support_z_cutoff is not None
                else np.zeros((len(occ_xyz),), dtype=bool)
            )
            in_ex = in_held | in_tool | in_rcap | in_support | in_goal
            if owner_keys is not None:
                excluded_measured_self_voxels = int(in_owned.sum())
                in_ex |= in_owned
            if np.any(in_ex):
                excluded_held_voxels = int(np.sum(in_held))
                excluded_tool_voxels = int(np.sum(in_tool & (~in_held)))
                excluded_robot_capsule_voxels = int(np.sum(in_rcap & (~in_held) & (~in_tool)))
                excluded_support_voxels = int(np.sum(in_support & (~in_held) & (~in_tool) & (~in_rcap)))
                excluded_goal_voxels = int(np.sum(in_goal & (~in_held) & (~in_tool) & (~in_rcap) & (~in_support)))
                occ_xyz = occ_xyz[~in_ex]
                tree = cKDTree(occ_xyz, balanced_tree=False, compact_nodes=False, leafsize=24) if len(occ_xyz) > 0 else None

        half_vox = 0.5 * self.voxel_size_m
        seg_pairs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)] if len(wps) > 1 else [(wps[0], wps[0])]

        def _owner_of_point(pt_w: np.ndarray) -> str | None:
            if not entity_states_3d:
                return None
            best_eid: str | None = None
            best_d = 0.025
            for eid, st in entity_states_3d.items():
                if eid in effective_exclude_ids:
                    continue
                d_b = float(_box_sdf_points(pt_w.reshape(1, 3), st.obb.center_array(), st.obb.rotation_matrix(), 0.5 * st.obb.extents_array())[0])
                if d_b <= best_d:
                    best_d = d_b
                    best_eid = eid
            return best_eid

        # 1. Pre-interpolate ALL segments into contiguous batched arrays for single-shot KD-tree & ray-carving queries!
        seg_meta: list[tuple[int, int, int, np.ndarray, float, float]] = []
        rot_chunks: list[np.ndarray] = []
        trans_chunks: list[np.ndarray] = []
        cursor_p = 0
        total_length = 0.0
        held_rot_r = (
            (float(np.linalg.norm(held_c_local)) + held_bound_r)
            if held_c_local is not None
            else held_bound_r
        )
        cap_max_reach = max(
            (
                max(
                    float(np.linalg.norm(np.asarray(c.p0_local_m, dtype=np.float64))),
                    float(np.linalg.norm(np.asarray(c.p1_local_m, dtype=np.float64))),
                )
                + float(c.radius_m)
                for c in capsules
            ),
            default=0.0,
        )
        eff_r_rot = max(held_rot_r, cap_max_reach, max(cap_radii))
        for seg_idx, (T0, T1) in enumerate(seg_pairs):
            rots_s, trans_s, alphas_s, seg_len = _interpolate_se3_segment(
                T0,
                T1,
                step_m=step_m,
                held_radius_m=eff_r_rot,
            )
            n_p = len(alphas_s)
            seg_meta.append((seg_idx, cursor_p, cursor_p + n_p, alphas_s, total_length, seg_len))
            rot_chunks.append(rots_s)
            trans_chunks.append(trans_s)
            cursor_p += n_p
            total_length += seg_len

        rots_all = np.concatenate(rot_chunks, axis=0)  # (P_tot, 3, 3)
        trans_all = np.concatenate(trans_chunks, axis=0)  # (P_tot, 3)
        p_tot = len(trans_all)

        # 2. Single-shot vectorized obstacle clearance across ALL poses in trajectory
        pose_min_clear = np.full((p_tot,), np.inf, dtype=np.float64)
        pose_occ_hits = np.zeros((p_tot,), dtype=np.int32)
        pose_contact_idx = np.full((p_tot,), -1, dtype=np.int64)

        if tree is not None:
            # 2a. Vectorized capsule checks across entire trajectory (1 bounded cKDTree.query per capsule!)
            for spine_loc, rad in zip(cap_spines, cap_radii):
                k_len = len(spine_loc)
                pts_world = np.einsum("pij,kj->pki", rots_all, spine_loc) + trans_all[:, None, :]
                dub = max(0.10, float(rad) + float(safety_margin_m) + half_vox + 0.05)
                dists, idxs = tree.query(pts_world.reshape(-1, 3), k=1, distance_upper_bound=dub)
                clearances = (dists - float(rad) - half_vox).reshape(p_tot, k_len)
                idxs_2d = idxs.reshape(p_tot, k_len)
                c_pose_min = clearances.min(axis=1)
                c_pose_arg = clearances.argmin(axis=1)
                better = c_pose_min < pose_min_clear
                pose_min_clear = np.where(better, c_pose_min, pose_min_clear)
                hits = clearances < float(safety_margin_m)
                pose_occ_hits += np.sum(hits, axis=1, dtype=np.int32)
                hit_poses = np.flatnonzero(np.any(hits, axis=1))
                for pi in hit_poses:
                    if pose_contact_idx[pi] < 0 or better[pi]:
                        c_i = int(idxs_2d[pi, int(c_pose_arg[pi])])
                        if c_i < len(occ_xyz):
                            pose_contact_idx[pi] = c_i

            # 2b. Fast pre-filtered exact rotated held-OBB collision check
            if held_obb is not None and held_half_ext is not None and held_c_local is not None and held_R_local is not None:
                search_r = held_bound_r + float(safety_margin_m) + half_vox + 0.005
                obb_centers_w = np.einsum("pij,j->pi", rots_all, held_c_local) + trans_all
                nn_dists, _ = tree.query(obb_centers_w, k=1, distance_upper_bound=search_r + 0.04)
                # Update lower-bound clearance cleanly for far poses; inspect exact rotated SDF only for near poses!
                near_poses = np.flatnonzero(nn_dists <= search_r)
                far_mask = nn_dists > search_r
                if np.any(far_mask):
                    far_bound = nn_dists[far_mask] - held_bound_r - half_vox
                    pose_min_clear[far_mask] = np.minimum(pose_min_clear[far_mask], far_bound)
                if len(near_poses) > 0:
                    cand_lists = tree.query_ball_point(obb_centers_w[near_poses], r=search_r)
                    for local_i, cand_idxs in enumerate(cand_lists):
                        if not cand_idxs:
                            continue
                        pi = int(near_poses[local_i])
                        cand_pts = occ_xyz[cand_idxs]
                        obb_R_w = rots_all[pi] @ held_R_local
                        d_box = _box_sdf_points(cand_pts, obb_centers_w[pi], obb_R_w, held_half_ext) - half_vox
                        min_j = int(np.argmin(d_box))
                        c_min = float(d_box[min_j])
                        prev_min_c = float(pose_min_clear[pi])
                        if c_min < prev_min_c:
                            pose_min_clear[pi] = c_min
                        hit_b = d_box < float(safety_margin_m)
                        if np.any(hit_b):
                            pose_occ_hits[pi] += int(np.sum(hit_b))
                            if pose_contact_idx[pi] < 0 or c_min < prev_min_c:
                                pose_contact_idx[pi] = int(cand_idxs[min_j])

        # 3. Single-shot vectorized tri-state positive free-space verification across ALL poses
        probes_all = np.einsum("pij,kj->pki", rots_all, all_probes_local) + trans_all[:, None, :]  # (P_tot, Q, 3)
        n_q = probes_all.shape[1]
        probes_flat = probes_all.reshape(-1, 3)
        free_flat_all, far_plane_free_probes = _classify_probes_observed_free_detailed(
            probes_flat,
            active_views,
            ray_free_margin_m=ray_free_margin_m,
        )
        # Probes strictly inside the initial held-object volume at T0 (or the initial tool capsule at T0
        # when opt-in `exclude_initial_tool_volume=True` actually excluded self-voxels there — never clearing
        # an unobserved blind pocket where 0 self-voxels existed!) are self-cleared so carrying an object or
        # unmasked close-up gripper pixels never trigger a false 0-step `unknown`.
        if (
            active_views
            and (
                ((excl_obbs or excl_spheres) and excluded_held_voxels > 0)
                or (excl_tool_capsules and excluded_tool_voxels > 0)
                or (goal_excl_r > 0.0 and excluded_goal_voxels > 0)
            )
            and np.any(~free_flat_all)
        ):
            unfree_idx = np.flatnonzero(~free_flat_all)
            self_occ = (
                _mask_in_held_excluded_volumes(probes_flat[unfree_idx])
                if ((excl_obbs or excl_spheres) and excluded_held_voxels > 0)
                else np.zeros((len(unfree_idx),), dtype=bool)
            )
            if excl_tool_capsules and excluded_tool_voxels > 0:
                self_occ |= _mask_in_tool_excluded_volumes(probes_flat[unfree_idx])
            if goal_excl_r > 0.0 and excluded_goal_voxels > 0:
                self_occ |= np.sum((probes_flat[unfree_idx] - goal_ref_xyz[None, :]) ** 2, axis=1) <= ((goal_excl_r + 0.010) ** 2)
            if np.any(self_occ):
                free_flat_all[unfree_idx[self_occ]] = True
        # Start-pose robot self-masking: probes strictly inside V_tool(T0) that project onto a localized
        # robot `exclude_mask` are self-cleared without touching downstream blind pockets (robot-capsule
        # self-clearing below enforces calibrated per-probe ray verification!).
        self_masked_start_probes = 0
        if start_tool_capsules and active_views and np.any(~free_flat_all):
            unfree_idx = np.flatnonzero(~free_flat_all)
            in_t0 = _mask_in_start_tool_volume(probes_flat[unfree_idx])
            if np.any(in_t0):
                t0_idx = unfree_idx[in_t0]
                t0_cleared = np.zeros((len(t0_idx),), dtype=bool)
                if any(v.exclude_mask is not None for v in active_views):
                    t0_cleared |= _classify_probes_in_localized_exclude_mask(
                        probes_flat[t0_idx],
                        active_views,
                        max_depth_behind_m=max(0.05, max(cap_radii) + 0.03),
                        ray_free_margin_m=ray_free_margin_m,
                    )
                if np.any(t0_cleared):
                    free_flat_all[t0_idx[t0_cleared]] = True
                    self_masked_start_probes = int(np.sum(t0_cleared))
        # Rigid-body self-robot capsule clearing: probes strictly inside `active_robot_caps`
        # (e.g. wrist/forearm directly above the gripper during vertical lifts or held transits)
        # cannot be co-occupied by an external rigid obstacle. Certify free ONLY when confirmed
        # per-probe by a calibrated camera ray hitting the robot link itself (never clearing blind
        # pockets behind the arm, out-of-FOV space, or links hidden behind an external occluder).
        self_robot_cap_probes = 0
        if active_robot_caps and active_views and np.any(~free_flat_all):
            unfree_idx = np.flatnonzero(~free_flat_all)
            rcap_ray_pad = robot_capsule_pad_m(self.voxel_size_m)
            rcap_cleared = _classify_probes_in_self_robot_capsules(
                probes_flat[unfree_idx],
                active_views,
                active_robot_caps,
                probe_strict_pad_m=max(0.006, 0.75 * self.voxel_size_m),
                front_margin_pad_m=max(float(ray_free_margin_m) + 0.004, rcap_ray_pad),
                ray_hit_pad_m=rcap_ray_pad,
                held_hit_fn=_mask_in_held_excluded_volumes if (excl_obbs or excl_spheres) else None,
                robot_confirmed_globally=bool(
                    excluded_robot_capsule_voxels > 0
                    or (snap is not None and snap.robot_capsule_filtered_points > 0)
                ),
            )
            if np.any(rcap_cleared):
                free_flat_all[unfree_idx[rcap_cleared]] = True
                self_robot_cap_probes = int(np.sum(rcap_cleared))
        # When `exclude_support_plane_m` is explicitly opted in, probes inside the tabletop
        # contact band are cleared ONLY if a calibrated ray positively reaches the support surface
        # (never clearing probes behind a foreground occluder!).
        if support_z_cutoff is not None and active_views and np.any(~free_flat_all):
            unfree_idx = np.flatnonzero(~free_flat_all)
            cand_pts = probes_flat[unfree_idx]
            eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
            in_band = (cand_pts[:, 2] >= eff_sup_z - 0.015) & (cand_pts[:, 2] <= support_z_cutoff + float(ray_free_margin_m) + 0.005)
            if np.any(in_band):
                band_pts = cand_pts[in_band]
                # Relax margin to negative surface-contact tolerance (-0.015m) ONLY for probes
                # whose Z lies in the excluded support-plane band, proving no occluder sits in front.
                band_visible = _classify_probes_observed_free(
                    band_pts,
                    active_views,
                    ray_free_margin_m=-0.015,
                )
                if np.any(band_visible):
                    free_flat_all[unfree_idx[in_band][band_visible]] = True
        # Merged-region free-space fusion (es-7vr): persisted calibrated close-up views from
        # `merge_region_observation` certify free-space inside registered cavities transiently
        # shadowed by the entering arm/held object (zero fabricated depth; obstacles already checked in Step 2!).
        merged_region_free_probes = 0
        merged_region_ids_used: set[str] = set()
        if region_free_memories and np.any(~free_flat_all):
            for rmem in region_free_memories:
                rviews = rmem.get("views")
                rb = rmem.get("bounds_xyz_m")
                if not rviews or rb is None or len(rb) < 6:
                    continue
                rem_u = np.flatnonzero(~free_flat_all)
                if len(rem_u) == 0:
                    break
                pts_u = probes_flat[rem_u]
                bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in rb[:6])
                in_rb = (
                    (pts_u[:, 0] >= bx0) & (pts_u[:, 0] <= bx1)
                    & (pts_u[:, 1] >= by0) & (pts_u[:, 1] <= by1)
                    & (pts_u[:, 2] >= bz0) & (pts_u[:, 2] <= bz1)
                )
                if not np.any(in_rb):
                    continue
                sub_u = rem_u[in_rb]
                reg_free = _classify_probes_observed_free(
                    probes_flat[sub_u],
                    rviews,
                    ray_free_margin_m=ray_free_margin_m,
                )
                if np.any(reg_free):
                    free_flat_all[sub_u[reg_free]] = True
                    merged_region_free_probes += int(np.sum(reg_free))
                    merged_region_ids_used.add(str(rmem.get("region_id", "")))
        # Calibrated multi-exposure registered free-space history (es-c8c): certifies probes currently
        # in robot_self_occlusion using verified prior exposures from the exact same camera registration
        # with zero tolerance relaxation; measured collisions from Step 2 strictly dominate!
        history_free_probes = 0
        history_source_obs_ids: tuple[str, ...] = ()
        if active_free_history and active_views and np.any(~free_flat_all):
            rem_h = np.flatnonzero(~free_flat_all)
            h_cleared, history_source_obs_ids = classify_probes_free_from_registered_history(
                probes_flat[rem_h],
                active_views,
                active_free_history,
                active_robot_caps,
                ray_free_margin_m=ray_free_margin_m,
                voxel_size_m=self.voxel_size_m,
            )
            if np.any(h_cleared):
                free_flat_all[rem_h[h_cleared]] = True
                history_free_probes = int(np.sum(h_cleared))
        free_by_pose_all = free_flat_all.reshape(p_tot, n_q)

        # 4. Aggregate exact per-segment verdicts & strict tri-state priority (blocked > unknown > clear)
        #    while keeping safe_travel_distance_m conservatively bounded by min(first_unknown, first_collision).
        first_collision_seg: int | None = None
        first_collision_sample = None
        first_unobserved_sample = None
        first_collision_dist: float | None = None
        first_collision_xyz: tuple[float, float, float] | None = None
        first_collision_eid: str | None = None
        first_unknown_seg: int | None = None
        first_unknown_dist: float | None = None
        global_min_clear: float | None = float(pose_min_clear.min()) if np.isfinite(pose_min_clear).any() else None
        total_probes_all = int(free_flat_all.size)
        free_probes_all = int(np.sum(free_flat_all))
        unobserved_pocket_pts: list[np.ndarray] = []
        seg_results: list[SweptSegmentResult] = []

        for seg_idx, p0_i, p1_i, alphas, seg_start_dist, seg_len in seg_meta:
            n_poses = p1_i - p0_i
            seg_c_arr = pose_min_clear[p0_i:p1_i]
            seg_min_clear: float | None = float(seg_c_arr.min()) if np.isfinite(seg_c_arr).any() else None
            seg_hits_arr = pose_occ_hits[p0_i:p1_i]
            seg_occ_hits = int(np.sum(seg_hits_arr))
            seg_first_contact: tuple[float, float, float] | None = None
            seg_block_eid: str | None = None
            seg_blocked_alpha: float | None = None

            hit_local = np.flatnonzero(seg_hits_arr > 0)
            if len(hit_local) > 0:
                first_p_loc = int(hit_local[0])
                seg_blocked_alpha = float(alphas[first_p_loc])
                c_idx = int(pose_contact_idx[p0_i + first_p_loc])
                if c_idx >= 0:
                    contact_pt = occ_xyz[c_idx]
                    seg_first_contact = (float(contact_pt[0]), float(contact_pt[1]), float(contact_pt[2]))
                    seg_block_eid = _owner_of_point(contact_pt)

            free_by_pose = free_by_pose_all[p0_i:p1_i]
            seg_free_count = int(np.sum(free_by_pose))
            seg_total_probes = int(free_by_pose.size)
            seg_unobs_count = seg_total_probes - seg_free_count
            seg_free_ratio = seg_free_count / float(max(1, seg_total_probes))

            pose_free_ratios = np.mean(free_by_pose, axis=1)
            unobs_poses = np.flatnonzero(pose_free_ratios < float(min_observed_free_ratio))
            seg_unobs_alpha = float(alphas[int(unobs_poses[0])]) if len(unobs_poses) else None
            if first_unobserved_sample is None and seg_unobs_alpha is not None:
                first_unobserved_sample = seg_start_dist + seg_unobs_alpha * seg_len
            if len(unobs_poses):
                unobs_pts = probes_all[p0_i:p1_i][unobs_poses][~free_by_pose[unobs_poses]]
                if len(unobs_pts):
                    unobserved_pocket_pts.append(unobs_pts)

            seg_status = swept_segment_observability_status(
                blocked=seg_blocked_alpha is not None,
                observed_free_ratio=seg_free_ratio,
                min_observed_free_ratio=float(min_observed_free_ratio),
            )
            if seg_status == "clear" and seg_unobs_alpha is not None:
                seg_status = "unknown"

            seg_results.append(
                SweptSegmentResult(
                    segment_index=seg_idx,
                    status=seg_status,
                    min_clearance_m=seg_min_clear,
                    observed_free_ratio=seg_free_ratio,
                    occupied_voxel_count=seg_occ_hits,
                    unobserved_voxel_count=seg_unobs_count,
                    first_contact_xyz_m=seg_first_contact,
                    blocking_entity_id=seg_block_eid,
                )
            )

            # Record earliest measured collision across ALL segments (never masked by earlier unknown!)
            if seg_blocked_alpha is not None and first_collision_seg is None:
                prev_alpha = max(0.0, seg_blocked_alpha - (1.0 / max(1, n_poses - 1)))
                first_collision_seg = seg_idx
                first_collision_sample = seg_start_dist + seg_blocked_alpha * seg_len
                first_collision_dist = seg_start_dist + prev_alpha * seg_len
                first_collision_xyz = seg_first_contact
                first_collision_eid = seg_block_eid

            # Record earliest conservative unknown boundary across ALL segments
            if (
                unknown_policy == "conservative"
                and first_unknown_seg is None
                and (seg_free_ratio < float(min_observed_free_ratio) or seg_unobs_alpha is not None)
            ):
                stop_alpha = seg_unobs_alpha if seg_unobs_alpha is not None else 0.0
                prev_alpha = max(0.0, stop_alpha - (1.0 / max(1, n_poses - 1)))
                first_unknown_seg = seg_idx
                first_unknown_dist = seg_start_dist + prev_alpha * seg_len

        overall_free_ratio = free_probes_all / float(max(1, total_probes_all))
        overall_decision, overall_reason = summarize_swept_observability(
            blocked=first_collision_seg is not None,
            observed_free_ratio=overall_free_ratio,
            min_observed_free_ratio=float(min_observed_free_ratio),
            unknown_policy=unknown_policy,
            has_unobserved_pose=first_unknown_seg is not None,
        )
        if first_collision_seg is not None:
            # Strict priority: measured physical collision (`blocked`) always dominates `unknown`!
            first_block_seg: int | None = first_collision_seg
            first_block_xyz: tuple[float, float, float] | None = first_collision_xyz
            blocking_eid: str | None = first_collision_eid
            assert first_collision_dist is not None
            if unknown_policy == "conservative" and first_unknown_dist is not None:
                safe_dist = min(first_collision_dist, first_unknown_dist)
            else:
                safe_dist = first_collision_dist
        elif overall_decision == "unknown":
            first_block_seg = first_unknown_seg if unknown_policy == "conservative" else None
            first_block_xyz = None
            blocking_eid = None
            safe_dist = first_unknown_dist if (unknown_policy == "conservative" and first_unknown_dist is not None) else 0.0
        else:
            first_block_seg = None
            first_block_xyz = None
            blocking_eid = None
            safe_dist = total_length

        safe_frac = (safe_dist / total_length) if total_length > 1e-9 else (1.0 if overall_decision == "clear" else 0.0)
        safe_frac = float(np.clip(safe_frac, 0.0, 1.0))

        can_reposition, rec_cam_role, rec_cam_id = summarize_camera_repositioning(active_views)
        rcap_occ_pad = robot_capsule_pad_m(self.voxel_size_m)
        all_unobs_pts = (
            probes_flat[~free_flat_all]
            if (total_probes_all > free_probes_all and len(probes_flat) == total_probes_all)
            else np.zeros((0, 3), dtype=np.float64)
        )
        all_unobs_cause: str | None = None
        all_unobs_counts: dict[str, int] | None = None
        if len(all_unobs_pts) > 0 and active_views:
            all_unobs_cause, all_unobs_counts = _classify_unobserved_probes_cause(
                all_unobs_pts,
                active_views,
                ray_free_margin_m=ray_free_margin_m,
                robot_capsules=active_robot_caps,
                ray_hit_pad_m=rcap_occ_pad,
            )
            self_occluded_ratio = all_unobs_counts["robot_self_occlusion"] / float(max(1, total_probes_all))
            external_foreground_occluded_ratio = (
                all_unobs_counts["foreground_occlusion"] / float(max(1, total_probes_all))
            )
        else:
            self_occluded_ratio = 0.0
            external_foreground_occluded_ratio = 0.0

        unknown_cause: str | None = None
        unknown_cause_counts: dict[str, int] | None = None
        reobs_hint: dict[str, Any] | None = None
        if overall_decision == "unknown":
            if unobserved_pocket_pts:
                all_u = np.vstack(unobserved_pocket_pts)
                u_ctr = tuple(float(v) for v in np.median(all_u, axis=0))
            else:
                u_ctr = tuple(float(v) for v in wps[min(len(wps) - 1, (first_block_seg or 0) + 1)][:3, 3])
                all_u = np.asarray([u_ctr], dtype=np.float64)
            if (
                unobserved_pocket_pts
                and all_unobs_counts is not None
                and all_unobs_cause is not None
                and len(all_u) == len(all_unobs_pts)
            ):
                unknown_cause = all_unobs_cause
                unknown_cause_counts = dict(all_unobs_counts)
            else:
                unknown_cause, unknown_cause_counts = _classify_unobserved_probes_cause(
                    all_u,
                    active_views,
                    ray_free_margin_m=ray_free_margin_m,
                    robot_capsules=active_robot_caps,
                    ray_hit_pad_m=rcap_occ_pad,
                )
            reobs_hint = _build_clearance_reobservation_hint(
                query_label="Swept trajectory",
                missing_evidence=("unobserved_swept_corridor_volume",),
                unknown_cause=unknown_cause,
                can_reposition=can_reposition,
                rec_cam_role=rec_cam_role,
                rec_cam_id=rec_cam_id,
                unobserved_centroid_xyz_m=u_ctr,
            )

        collision_phase, dist_to_goal_m = _classify_swept_collision_phase(
            first_block_xyz if overall_decision == "blocked" else None,
            first_block_seg if overall_decision == "blocked" else None,
            first_collision_dist if overall_decision == "blocked" else None,
            goal_ref_xyz=goal_ref_xyz,
            total_length_m=total_length,
            num_segments=len(seg_pairs),
            exclude_goal_radius_m=goal_excl_r,
            max_capsule_radius_m=max(cap_radii),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        verdict_metrics: dict[str, Any] = {
            "clearance_field_version": resolved_version,
            "occupied_voxel_count": int(len(occ_xyz)),
            "excluded_held_voxel_count": int(excluded_held_voxels),
            "excluded_tool_voxel_count": int(excluded_tool_voxels),
            "excluded_observed_robot_surface_voxel_count": excluded_measured_self_voxels,
            "excluded_goal_voxel_count": int(excluded_goal_voxels),
            "excluded_goal_entity_ids": sorted(goal_excl_ids),
            "exclude_goal_radius_m": float(goal_excl_r),
            "exclude_target_xyz_m": [round(float(v), 5) for v in goal_ref_xyz] if (exclude_target_xyz_m is not None or goal_excl_r > 0.0) else None,
            "collision_phase": collision_phase,
            "distance_to_goal_m": round(float(dist_to_goal_m), 5) if dist_to_goal_m is not None else None,
            "unknown_cause": unknown_cause,
            "self_occluded_ratio": round(float(self_occluded_ratio), 5),
            "external_foreground_occluded_ratio": round(float(external_foreground_occluded_ratio), 5),
            "camera_repositioning_supported": can_reposition,
            "excluded_robot_capsule_voxel_count": int(
                excluded_robot_capsule_voxels + (snap.robot_capsule_filtered_points if snap is not None else 0)
            ),
            "excluded_support_voxel_count": int(excluded_support_voxels),
            "self_masked_start_probe_count": int(self_masked_start_probes),
            "self_robot_capsule_cleared_probe_count": int(self_robot_cap_probes),
            "observed_free_far_plane_probes": int(far_plane_free_probes),
            "far_plane_free_space_used": bool(far_plane_free_probes > 0),
            "merged_region_free_probes": int(merged_region_free_probes),
            "used_merged_region_memory": bool(merged_region_free_probes > 0),
            "merged_region_ids_used": sorted(merged_region_ids_used),
            "history_free_probes": int(history_free_probes),
            "used_registered_free_history": bool(history_free_probes > 0),
            "history_source_observation_ids": list(history_source_obs_ids),
            "history_invalidations": dict(active_hist_inv or {}),
            "spatial_excluded_held_entity_ids": sorted(spatial_excl_ids),
            "fabricated_depth": False,
            "denoised_isolated_voxel_count": int(snap.denoised_isolated_voxel_count) if snap is not None else 0,
            "exclude_support_plane_m": float(exclude_support_plane_m) if exclude_support_plane_m is not None else None,
            "excluded_entity_ids": list(effective_exclude_ids),
            "confirmed_held_entity_ids": list(confirmed_held_ids),
            "caller_excluded_entity_ids": list(caller_exclude_ids),
            "active_camera_count": len(active_views),
            "unknown_policy": unknown_policy,
            "min_observed_free_ratio": float(min_observed_free_ratio),
            "safety_margin_m": float(safety_margin_m),
            "held_obb_frame": held_obb_frame,
        }
        if unknown_cause_counts is not None:
            verdict_metrics["unknown_cause_counts"] = unknown_cause_counts
        if held_obb_local_offset_m is not None:
            verdict_metrics["held_obb_local_offset_m"] = round(held_obb_local_offset_m, 5)
        if held_obb_frame_warning is not None:
            verdict_metrics["held_obb_frame_warning"] = held_obb_frame_warning

        return SweptCollisionVerdict(
            decision=overall_decision,
            first_collision_path_distance_m=first_collision_sample,
            first_unobserved_path_distance_m=first_unobserved_sample,
            cursor=cursor,
            safe_travel_fraction=safe_frac,
            safe_travel_distance_m=float(safe_dist),
            total_path_length_m=float(total_length),
            min_clearance_m=global_min_clear,
            observed_free_ratio=overall_free_ratio,
            first_blocking_segment=first_block_seg,
            first_blocking_xyz_m=first_block_xyz,
            blocking_entity_id=blocking_eid,
            segments=tuple(seg_results),
            reobservation_hint=reobs_hint,
            latency_ms=elapsed_ms,
            reason=overall_reason,
            metrics=verdict_metrics,
            collision_phase=collision_phase,
            distance_to_goal_m=dist_to_goal_m,
            unknown_cause=unknown_cause,
            camera_repositioning_supported=can_reposition,
        )

    def get_occupied_points_world(
        self,
        *,
        field_version: int | None = None,
        exclude_support_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    ) -> np.ndarray:
        """Return filtered world-frame occupied voxel centers for a retained clearance-field version."""
        with self._snap_lock:
            if field_version is not None:
                snap = self._snapshots.get(int(field_version))
                if snap is None:
                    raise KeyError(f"Clearance field version {field_version!r} is not retained")
            else:
                snap = self._snapshots.get(self._version)
        occ_xyz = snap.voxel_xyz if snap is not None else self._voxel_xyz
        if len(occ_xyz) == 0:
            return np.empty((0, 3), dtype=np.float64)
        keep = np.ones(len(occ_xyz), dtype=bool)
        if exclude_support_z_m is not None:
            keep &= occ_xyz[:, 2] > float(exclude_support_z_m)
        all_caps: list[Capsule3D] = []
        if snap is not None and snap.robot_link_capsules_world:
            all_caps.extend(snap.robot_link_capsules_world)
        if robot_link_capsules_world:
            all_caps.extend(normalize_world_capsules(robot_link_capsules_world))
        if all_caps and np.any(keep):
            in_rob = mask_points_in_world_capsules(occ_xyz[keep], all_caps, pad_m=self.voxel_size_m + 0.008)
            if np.any(in_rob):
                k_idx = np.flatnonzero(keep)
                keep[k_idx[in_rob]] = False
        return occ_xyz[keep].copy()

    def evaluate_grasp_proposals_clearance(
        self,
        proposals: Sequence[Mapping[str, Any]],
        *,
        field_version: int | None = None,
        exclude_entity_obb: OrientedBox3D | None = None,
        exclude_bounds_xyz: tuple[float, float, float, float, float, float] | None = None,
        support_plane_z_m: float | None = None,
        support_clearance_margin_m: float = 0.012,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        surface_owner: tuple[str, str] | None = None,
        safety_margin_m: float = 0.004,
        ray_free_margin_m: float = 0.015,
    ) -> list[tuple[str, float | None]]:
        """Batch-check neighbor obstacle clearance for candidate two-finger 6-DoF grasp proposals.

        Excludes the target entity's own 3D volume (OBB or bounds), support plane below
        ``support_plane_z_m + support_clearance_margin_m``, and ``robot_link_capsules_world`` so
        only genuine external neighbor obstacles are checked. Returns ``(decision, clearance_m)``
        per proposal where ``decision`` is ``"clear" | "blocked" | "unknown" | "unchecked"``.
        """
        if not proposals:
            return []
        with self._snap_lock:
            if field_version is not None:
                snap = self._snapshots.get(int(field_version))
                if snap is None:
                    return [("unchecked", None) for _ in proposals]
            else:
                snap = self._snapshots.get(self._version)
        if snap is None:
            occ_xyz = self._voxel_xyz
            active_views = list(self._views_by_cam.values())
        else:
            occ_xyz = snap.voxel_xyz
            active_views = list(snap.views_by_cam.values())
            owner_keys = (snap.owner_voxel_keys or {}).get(surface_owner) if surface_owner is not None else None
            if owner_keys is not None and len(snap.voxel_keys) == len(occ_xyz) and len(occ_xyz) > 0:
                in_owned = np.isin(snap.voxel_keys, owner_keys, assume_unique=True)
                if np.any(in_owned):
                    occ_xyz = occ_xyz[~in_owned]
        all_caps: list[Capsule3D] = []
        if snap is not None and snap.robot_link_capsules_world:
            all_caps.extend(snap.robot_link_capsules_world)
        if robot_link_capsules_world:
            all_caps.extend(normalize_world_capsules(robot_link_capsules_world))
        return _evaluate_grasp_proposals_clearance_core(
            proposals,
            occ_xyz=occ_xyz,
            active_views=active_views,
            voxel_size_m=self.voxel_size_m,
            exclude_entity_obb=exclude_entity_obb,
            exclude_bounds_xyz=exclude_bounds_xyz,
            support_plane_z_m=support_plane_z_m,
            support_clearance_margin_m=support_clearance_margin_m,
            robot_link_capsules_world=tuple(all_caps),
            safety_margin_m=safety_margin_m,
            ray_free_margin_m=ray_free_margin_m,
        )

    def snapshot_robot_capsules(self, field_version: int | None = None) -> tuple[Capsule3D, ...]:
        """Return the robot link capsules used when building ``field_version`` (or HEAD)."""
        with self._snap_lock:
            snap = self._snapshots.get(int(field_version) if field_version is not None else self._version)
            return snap.robot_link_capsules_world if snap is not None else ()

    def evaluate_tool_pose_clearance(
        self,
        pose_4x4: np.ndarray | Sequence[Any],
        tool_capsules_local: Sequence[Capsule3D | Mapping[str, Any]],
        *,
        field_version: int | None = None,
        exclude_entity_obb: OrientedBox3D | None = None,
        exclude_bounds_xyz: tuple[float, float, float, float, float, float] | None = None,
        support_plane_z_m: float | None = None,
        support_clearance_margin_m: float = 0.015,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        surface_owner: tuple[str, str] | None = None,
        safety_margin_m: float = 0.008,
        ray_free_margin_m: float = 0.012,
    ) -> dict[str, Any]:
        """Verify full registered tool-capsule clearance and FOV visibility at one candidate SE(3) pose."""
        if not tool_capsules_local:
            return {"decision": "unchecked", "in_fov_all": True, "unknown_cause": None}
        with self._snap_lock:
            if field_version is not None:
                snap = self._snapshots.get(int(field_version))
                if snap is None:
                    return {"decision": "unchecked", "in_fov_all": True, "unknown_cause": None}
            else:
                snap = self._snapshots.get(self._version)
        occ_xyz = snap.voxel_xyz if snap is not None else self._voxel_xyz
        owner_xyz: np.ndarray | None = None
        if snap is not None and surface_owner is not None and len(snap.voxel_keys) == len(occ_xyz) and len(occ_xyz) > 0:
            owner_keys = (snap.owner_voxel_keys or {}).get(surface_owner)
            if owner_keys is not None:
                in_owned = np.isin(snap.voxel_keys, owner_keys, assume_unique=True)
                if np.any(in_owned):
                    owner_xyz = occ_xyz[in_owned]
                    occ_xyz = occ_xyz[~in_owned]
        active_views = list(snap.views_by_cam.values()) if snap is not None else list(self._views_by_cam.values())
        all_rcaps: list[Capsule3D] = []
        if snap is not None and snap.robot_link_capsules_world:
            all_rcaps.extend(snap.robot_link_capsules_world)
        if robot_link_capsules_world:
            all_rcaps.extend(normalize_world_capsules(robot_link_capsules_world))
        norm_tool = normalize_world_capsules(tool_capsules_local)
        hist_map = snap.free_history_by_cam if snap is not None else None
        hist_fn = (
            (lambda pts: classify_probes_free_from_registered_history(
                pts,
                active_views,
                hist_map,
                all_rcaps,
                ray_free_margin_m=float(ray_free_margin_m),
                voxel_size_m=self.voxel_size_m,
            )[0])
            if hist_map
            else None
        )
        return _evaluate_tool_pose_clearance_core(
            np.asarray(pose_4x4, dtype=np.float64),
            norm_tool,
            occ_xyz=occ_xyz,
            active_views=active_views,
            voxel_size_m=self.voxel_size_m,
            exclude_entity_obb=exclude_entity_obb,
            exclude_bounds_xyz=exclude_bounds_xyz,
            support_plane_z_m=support_plane_z_m,
            support_clearance_margin_m=support_clearance_margin_m,
            robot_link_capsules_world=tuple(all_rcaps),
            safety_margin_m=safety_margin_m,
            ray_free_margin_m=ray_free_margin_m,
            robot_confirmed_globally=bool(snap is not None and snap.robot_capsule_filtered_points > 0),
            history_free_fn=hist_fn,
            surface_owner=surface_owner,
            owner_surface_xyz=owner_xyz,
        )

    def check_whole_arm_clearance(self, link_capsule_frames, **kwargs: Any) -> SweptCollisionVerdict:
        """Read-only tri-state 3D clearance over FK whole-arm world-frame link capsules.

        Orchestration lives in :mod:`evidencescene.volumetric.whole_arm_field_entry`.
        """
        return _check_whole_arm_clearance_entry(self, link_capsule_frames, **kwargs)
