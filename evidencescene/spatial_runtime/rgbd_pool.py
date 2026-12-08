"""Bounded RGB-D revision retention pool, cursor pinning, two-level cursor resolution, and ClearanceField resolution."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as _ScipyRotation

from evidencescene.contact_verification import CalibratedDepthRayView
from evidencescene.spatial_runtime.types import _rgbd_buffer_sample_sig
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    RegisteredDepth,
    RevisionConflict,
    SceneCapacityError,
    SceneCursor,
    SpatialSnapshot,
    VerifiedDepthBuffer,
)
from evidencescene.volumetric import VolumetricClearanceField


class RgbdPoolMixin:
    """Mixin owning bounded RGB-D observation retention, cursor pins, and ClearanceField cache resolution."""

    def _peek_rgbd_depth_digest_locked(
        self,
        *,
        rgb_u8: np.ndarray,
        depth_f32: np.ndarray,
        vm_b: np.ndarray | None,
        em_b: np.ndarray | None,
        sig: tuple[Any, ...],
        min_depth_m: float = 0.04,
        max_depth_m: float = 2.60,
    ) -> tuple[bytes, str] | None:
        cand_ids = self._rgbd_buf_by_sig.get(sig)
        if not cand_ids:
            return None
        d_range = (round(float(min_depth_m), 6), round(float(max_depth_m), 6))
        for bid in cand_ids:
            entry = self._rgbd_buf_pool.get(bid)
            if entry is None:
                continue
            mm_hit = entry.get("depth_mm_by_range", {}).get(d_range)
            if mm_hit is None:
                continue
            if not np.array_equal(entry["depth_m"], depth_f32, equal_nan=True):
                continue
            if not np.array_equal(entry["rgb"], rgb_u8):
                continue
            if (vm_b is None) != (entry["valid_mask"] is None):
                continue
            if vm_b is not None and not np.array_equal(entry["valid_mask"], vm_b):
                continue
            if (em_b is None) != (entry["exclude_mask"] is None):
                continue
            if em_b is not None and not np.array_equal(entry["exclude_mask"], em_b):
                continue
            return mm_hit
        return None


    def _dedup_pin_rgbd_view_locked(
        self,
        *,
        camera_id: str,
        observation_id: str,
        rgb_u8: np.ndarray,
        depth_f32: np.ndarray,
        intrinsics_3x3: np.ndarray,
        camera_position_m: tuple[float, float, float],
        camera_quaternion_wxyz: tuple[float, float, float, float],
        sensor_clock_id: str,
        observation_ns: int,
        valid_mask: np.ndarray | None,
        exclude_mask: np.ndarray | None,
        camera_role: str,
        camera_convention: str = "opencv",
        min_depth_m: float = 0.04,
        max_depth_m: float = 2.60,
        far_plane_is_free_space: bool = False,
        precomputed_sig: tuple[Any, ...] | None = None,
        precomputed_depth_mm_bytes: bytes | None = None,
        precomputed_depth_mm_sha256: str | None = None,
    ) -> tuple[Any, int, VerifiedDepthBuffer]:
        """Deduplicate identical immutable RGB-D arrays across revisions via fast signature + exact check."""
        from evidencescene.spatial_relations.camera import CalibratedCameraObservation, masked_depth_m_to_uint16_mm

        vm_b = np.asarray(valid_mask, dtype=np.bool_) if valid_mask is not None else None
        em_b = np.asarray(exclude_mask, dtype=np.bool_) if exclude_mask is not None else None
        sig = precomputed_sig if precomputed_sig is not None else _rgbd_buffer_sample_sig(rgb_u8, depth_f32, vm_b, em_b)
        d_range = (round(float(min_depth_m), 6), round(float(max_depth_m), 6))

        cand_ids = self._rgbd_buf_by_sig.get(sig)
        if cand_ids:
            for bid in cand_ids:
                entry = self._rgbd_buf_pool.get(bid)
                if entry is None:
                    continue
                if not np.array_equal(entry["depth_m"], depth_f32, equal_nan=True):
                    continue
                if not np.array_equal(entry["rgb"], rgb_u8):
                    continue
                if (vm_b is None) != (entry["valid_mask"] is None):
                    continue
                if vm_b is not None and not np.array_equal(entry["valid_mask"], vm_b):
                    continue
                if (em_b is None) != (entry["exclude_mask"] is None):
                    continue
                if em_b is not None and not np.array_equal(entry["exclude_mask"], em_b):
                    continue
                # Construct & validate observation BEFORE mutating refcount so failures never leak!
                k_ro = np.array(intrinsics_3x3, dtype=np.float64, copy=True)
                k_ro.setflags(write=False)
                obs = CalibratedCameraObservation.from_shared_buffers(
                    camera_id=camera_id,
                    observation_id=observation_id,
                    rgb=entry["rgb"],
                    depth_m=entry["depth_m"],
                    intrinsics_matrix=k_ro,
                    camera_position_m=camera_position_m,
                    camera_quaternion_wxyz=camera_quaternion_wxyz,
                    sensor_clock_id=sensor_clock_id,
                    observation_ns=observation_ns,
                    camera_convention=camera_convention,
                    min_depth_m=min_depth_m,
                    max_depth_m=max_depth_m,
                    valid_mask=entry["valid_mask"],
                    exclude_mask=entry["exclude_mask"],
                    camera_role=camera_role,
                    far_plane_is_free_space=bool(far_plane_is_free_space),
                )
                mm_map = entry.setdefault("depth_mm_by_range", {})
                mm_cached = mm_map.get(d_range)
                if mm_cached is not None:
                    mm_bytes, mm_sha = mm_cached
                else:
                    if precomputed_depth_mm_bytes is not None and precomputed_depth_mm_sha256 is not None:
                        mm_bytes = precomputed_depth_mm_bytes
                        mm_sha = precomputed_depth_mm_sha256
                    else:
                        mm_bytes = masked_depth_m_to_uint16_mm(
                            entry["depth_m"],
                            min_depth_m=min_depth_m,
                            max_depth_m=max_depth_m,
                            valid_mask=entry["valid_mask"],
                            exclude_mask=entry["exclude_mask"],
                        ).tobytes()
                        mm_sha = hashlib.sha256(mm_bytes).hexdigest()
                    # Only charge extra bytes if the quantized bytes differ from an already-cached range
                    already_stored = any(existing_b == mm_bytes for existing_b, _ in mm_map.values())
                    if already_stored:
                        for existing_b, existing_s in mm_map.values():
                            if existing_b == mm_bytes:
                                mm_bytes, mm_sha = existing_b, existing_s
                                break
                    else:
                        entry["nbytes"] = int(entry["nbytes"]) + len(mm_bytes)
                        self._retained_rgbd_bytes += len(mm_bytes)
                    mm_map[d_range] = (mm_bytes, mm_sha)
                vbuf = VerifiedDepthBuffer(
                    camera_frame=camera_id,
                    calibration_id=obs.calibration_id,
                    depth_mm_sha256=mm_sha,
                    image_shape=(obs.image_height, obs.image_width),
                    _data=mm_bytes,
                    observation_id=observation_id,
                )
                entry["refcount"] += 1
                self._rgbd_shared_hits += 1
                return obs, bid, vbuf

        # Novel frame: copy once into immutable read-only buffers and charge bytes once in pool
        obs = CalibratedCameraObservation(
            camera_id=camera_id,
            observation_id=observation_id,
            rgb=rgb_u8,
            depth_m=depth_f32,
            intrinsics_matrix=intrinsics_3x3,
            camera_position_m=camera_position_m,
            camera_quaternion_wxyz=camera_quaternion_wxyz,
            sensor_clock_id=sensor_clock_id,
            observation_ns=observation_ns,
            camera_convention=camera_convention,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            valid_mask=vm_b,
            exclude_mask=em_b,
            camera_role=camera_role,
            far_plane_is_free_space=bool(far_plane_is_free_space),
        )
        if precomputed_depth_mm_bytes is not None and precomputed_depth_mm_sha256 is not None:
            mm_bytes = precomputed_depth_mm_bytes
            mm_sha = precomputed_depth_mm_sha256
        else:
            mm_bytes = masked_depth_m_to_uint16_mm(
                obs.depth_m,
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                valid_mask=obs.valid_mask,
                exclude_mask=obs.exclude_mask,
            ).tobytes()
            mm_sha = hashlib.sha256(mm_bytes).hexdigest()
        vbuf = VerifiedDepthBuffer(
            camera_frame=camera_id,
            calibration_id=obs.calibration_id,
            depth_mm_sha256=mm_sha,
            image_shape=(obs.image_height, obs.image_width),
            _data=mm_bytes,
            observation_id=observation_id,
        )
        self._rgbd_buf_seq += 1
        bid = self._rgbd_buf_seq
        nbytes = int(obs.payload_bytes) + len(mm_bytes)
        self._rgbd_buf_pool[bid] = {
            "sig": sig,
            "rgb": obs.rgb,
            "depth_m": obs.depth_m,
            "valid_mask": obs.valid_mask,
            "exclude_mask": obs.exclude_mask,
            "depth_mm_by_range": {d_range: (mm_bytes, mm_sha)},
            "nbytes": nbytes,
            "refcount": 1,
        }
        self._rgbd_buf_by_sig.setdefault(sig, []).append(bid)
        self._retained_rgbd_bytes += nbytes
        return obs, bid, vbuf


    def _archive_region_baselines_before_eviction_locked(self, rev_key: tuple[int, int]) -> None:
        """Archive lightweight 5 mm cavity heightfields before evicting heavy RGB-D buffers (es-wk8)."""
        receptacles = getattr(self._store, "_aux_receptacles", None)
        if not receptacles:
            return
        views = self._rgbd_views_by_cursor.get(rev_key)
        if not views:
            return
        ep, rev = int(rev_key[0]), int(rev_key[1])
        head = self._store.snapshot()
        if ep != int(head.cursor.epoch):
            return
        archive = self._store._aux_region_cursor_baselines
        from evidencescene.spatial_relations.geometry import build_world_heightfield

        views_list = list(views.values())
        obs_ids = {str(cid): str(getattr(v, "observation_id", "")) for cid, v in views.items()}
        rev_cur = SceneCursor(head.cursor.scene_id, ep, rev)
        snap_old = self._store.snapshot_at(rev_cur)
        old_states = snap_old.entity_states_3d if snap_old is not None else {}
        for rid, rec_model in list(receptacles.items()):
            akey = (str(rid), ep, rev)
            if akey in archive:
                continue
            ob = getattr(rec_model, "outer_bounds_xy_m", None)
            if ob is None or len(ob) < 4:
                continue
            fl_z = float(getattr(rec_model, "floor_z_m", 0.0))
            rm_z = float(getattr(rec_model, "rim_z_m", fl_z + 0.08))
            pitch = 0.005
            bz, bo = build_world_heightfield(
                views_list,
                bounds_xy_m=(float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])),
                z_min_m=fl_z - 0.025,
                z_max_m=max(rm_z + 0.14, fl_z + 0.22),
                pitch_m=pitch,
            )
            in_b = getattr(rec_model, "interior_bounds_xy_m", ob)
            in_x0, in_x1, in_y0, in_y1 = float(in_b[0]), float(in_b[1]), float(in_b[2]), float(in_b[3])
            eids_in_cav: list[str] = []
            for b_eid, b_st in old_states.items():
                if hasattr(b_st, "obb") and b_st.obb is not None:
                    bc = b_st.obb.center_xyz_m
                    if (
                        (in_x0 - 0.015) <= float(bc[0]) <= (in_x1 + 0.015)
                        and (in_y0 - 0.015) <= float(bc[1]) <= (in_y1 + 0.015)
                    ):
                        eids_in_cav.append(str(b_eid))
            bz_f32 = np.asarray(bz, dtype=np.float32)
            bo_b = np.asarray(bo, dtype=bool)
            bz_f32.setflags(write=False)
            bo_b.setflags(write=False)
            archive[akey] = {
                "z_m": bz_f32,
                "obs": bo_b,
                "outer_bounds_xy_m": (float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])),
                "pitch_m": pitch,
                "entity_ids_in_cavity": tuple(eids_in_cav),
                "observation_ids": obs_ids,
                "cursor": rev_cur,
            }
        max_arch = 256
        if len(archive) > max_arch:
            for drop_k in sorted(archive.keys(), key=lambda k: (k[1], k[2], k[0]))[: len(archive) - max_arch]:
                archive.pop(drop_k, None)


    def _release_buf_ids_locked(self, buf_ids: Mapping[str, int]) -> None:
        for bid in buf_ids.values():
            entry = self._rgbd_buf_pool.get(bid)
            if entry is None:
                continue
            entry["refcount"] -= 1
            if entry["refcount"] <= 0:
                self._retained_rgbd_bytes = max(0, self._retained_rgbd_bytes - int(entry["nbytes"]))
                sig = entry["sig"]
                self._rgbd_buf_pool.pop(bid, None)
                sig_list = self._rgbd_buf_by_sig.get(sig)
                if sig_list is not None:
                    try:
                        sig_list.remove(bid)
                    except ValueError:
                        pass
                    if not sig_list:
                        self._rgbd_buf_by_sig.pop(sig, None)


    def _release_rgbd_revision_locked(self, rev_key: tuple[int, int]) -> None:
        self._rgbd_views_by_cursor.pop(rev_key, None)
        self._rgbd_record_meta_by_cursor.pop(rev_key, None)
        meta = self._rgbd_meta_by_cursor.pop(rev_key, None)
        if meta is None:
            return
        buf_ids = meta[1]
        self._release_buf_ids_locked(buf_ids)


    def _store_rgbd_views_locked(
        self,
        cursor: SceneCursor,
        views: Mapping[str, Any],
        *,
        observation_ns: int | None = None,
        sensor_clock_id: str | None = None,
        buf_ids: Mapping[str, int] | None = None,
        record_meta: Mapping[str, Any] | None = None,
    ) -> None:
        if not views:
            return
        key = (int(cursor.epoch), int(cursor.revision))
        obs_ns_val = int(observation_ns) if observation_ns is not None else int(self._last_obs_ns)
        if sensor_clock_id is None:
            first_v = next(iter(views.values()), None)
            clk_val = str(getattr(first_v, "sensor_clock_id", self._last_clock_id) or self._last_clock_id)
        else:
            clk_val = str(sensor_clock_id)
        if key in self._rgbd_views_by_cursor:
            self._release_rgbd_revision_locked(key)
        else:
            self._rgbd_view_order.append(key)
        self._rgbd_views_by_cursor[key] = dict(views)
        self._rgbd_meta_by_cursor[key] = (obs_ns_val, dict(buf_ids) if buf_ids is not None else {}, clk_val)
        if record_meta is not None:
            self._rgbd_record_meta_by_cursor[key] = dict(record_meta)
        self._rgbd_total_stored_obs += len(views)

        # Deterministic oldest-first eviction honoring:
        #   1) max_retained_rgbd_revisions
        #   2) max_retained_rgbd_window_ns (same-clock time window, if configured)
        #   3) max_retained_rgbd_bytes (never evicting the newest committed revision or pinned cursors)
        self._evict_rgbd_views_locked(protect_key=key, newest_obs_ns=obs_ns_val, newest_clock_id=clk_val)


    def _evict_rgbd_views_locked(
        self,
        *,
        protect_key: tuple[int, int] | None = None,
        newest_obs_ns: int | None = None,
        newest_clock_id: str | None = None,
    ) -> None:
        pinned_rgbd_keys = {
            entry["rgbd_key"]
            for entry in self._pinned_cursors.values()
            if entry.get("rgbd_key") is not None
        }
        obs_ns_val = int(newest_obs_ns) if newest_obs_ns is not None else int(self._last_obs_ns)
        eff_clk = str(newest_clock_id) if newest_clock_id is not None else str(self._last_clock_id)
        while len(self._rgbd_views_by_cursor) > 1 and self._rgbd_view_order:
            # Find oldest unpinned, unprotected retained RGB-D key
            evict_idx: int | None = None
            oldest: tuple[int, int] | None = None
            for idx, cand in enumerate(self._rgbd_view_order):
                if cand not in self._rgbd_views_by_cursor:
                    evict_idx = idx
                    oldest = cand
                    break
                if cand == protect_key or cand in pinned_rgbd_keys:
                    continue
                evict_idx = idx
                oldest = cand
                break
            if evict_idx is None or oldest is None:
                break
            if oldest not in self._rgbd_views_by_cursor:
                del self._rgbd_view_order[evict_idx]
                continue
            unpinned_count = sum(1 for k in self._rgbd_views_by_cursor if k not in pinned_rgbd_keys)
            evict_reason: str | None = None
            if unpinned_count > self._max_retained_rgbd_revisions:
                evict_reason = "count"
            elif self._max_retained_rgbd_window_ns is not None:
                oldest_meta = self._rgbd_meta_by_cursor.get(oldest)
                if oldest_meta is not None:
                    oldest_clk = str(oldest_meta[2]) if len(oldest_meta) >= 3 else eff_clk
                    if oldest_clk == eff_clk and (obs_ns_val - oldest_meta[0]) > self._max_retained_rgbd_window_ns:
                        evict_reason = "window"
            if evict_reason is None and self._retained_rgbd_bytes > self._max_retained_rgbd_bytes:
                evict_reason = "bytes"
            if evict_reason is None:
                break
            del self._rgbd_view_order[evict_idx]
            self._archive_region_baselines_before_eviction_locked(oldest)
            self._release_rgbd_revision_locked(oldest)
            self._rgbd_evicted_revisions += 1
            self._rgbd_evicted_any = True
            if evict_reason == "count":
                self._rgbd_evicted_for_count += 1
            elif evict_reason == "window":
                self._rgbd_evicted_for_window += 1
            else:
                self._rgbd_evicted_for_bytes += 1


    def _find_rgbd_key_for_snapshot_locked(self, snap: SpatialSnapshot) -> tuple[int, int] | None:
        if not snap.semantic_views:
            return None
        ep = int(snap.cursor.epoch)
        rev = int(snap.cursor.revision)
        for cap_rev in sorted((r for (c_ep, r) in self._rgbd_views_by_cursor.keys() if c_ep == ep and r <= rev), reverse=True):
            views = self._rgbd_views_by_cursor.get((ep, cap_rev))
            if views and all(
                cid in views and getattr(views[cid], "observation_id", None) == sem.observation_id
                for cid, sem in snap.semantic_views.items()
            ):
                return (ep, cap_rev)
        return None


    def is_ephemeral_cursor(self, cursor: SceneCursor | Mapping[str, Any] | None) -> bool:
        """Return True if ``cursor`` came from a non-retained ephemeral substep (e.g., ``track_step_fast(retain_frames=False)``)."""
        if cursor is None:
            return False
        if isinstance(cursor, Mapping):
            if str(cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep":
                return True
            if cursor.get("pinnable") is False:
                return True
            raw = cursor.get("cursor", cursor)
        else:
            raw = cursor
        try:
            q_cur = self._parse_cursor(raw)
        except Exception:
            return False
        with self._lock:
            snap = self._store.snapshot_at(q_cur)
            if snap is not None and getattr(snap, "cursor_kind", "full_observation") == "ephemeral_substep":
                return True
            return (int(q_cur.epoch), int(q_cur.revision)) in self._ephemeral_cursor_keys


    def resolve_full_observation_cursor(self, cursor: SceneCursor | Mapping[str, Any] | None = None) -> SceneCursor | None:
        """Resolve ``cursor`` to the latest revision-aligned full-observation cursor with retained RGB-D views."""
        with self._lock:
            head = self._store.snapshot()
            snap = head if cursor is None else self._store.snapshot_at(self._parse_cursor(cursor))
            if snap is None:
                return None
            key = (int(snap.cursor.epoch), int(snap.cursor.revision))
            is_ephem = getattr(snap, "cursor_kind", "full_observation") == "ephemeral_substep" or (
                key in self._ephemeral_cursor_keys
            )
            if not is_ephem:
                return snap.cursor
            ptr = getattr(snap, "last_full_observation_cursor", None)
            if ptr is not None and self._store.snapshot_at(ptr) is not None:
                return ptr
            rgbd_key = self._find_rgbd_key_for_snapshot_locked(snap)
            if rgbd_key is not None:
                cand = SceneCursor(scene_id=snap.cursor.scene_id, epoch=int(rgbd_key[0]), revision=int(rgbd_key[1]))
                if self._store.snapshot_at(cand) is not None:
                    return cand
            ep = int(snap.cursor.epoch)
            for r in range(int(snap.cursor.revision) - 1, 0, -1):
                if (ep, r) in self._ephemeral_cursor_keys:
                    continue
                cand = SceneCursor(scene_id=snap.cursor.scene_id, epoch=ep, revision=r)
                if self._store.snapshot_at(cand) is not None:
                    return cand
            return snap.cursor


    def pin_cursor(
        self,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Pin a retained milestone cursor against snapshot, RGB-D, and clearance-field eviction."""
        is_ephem_hint = isinstance(cursor, Mapping) and (
            str(cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
            or cursor.get("pinnable") is False
        )
        raw_cur = cursor.get("cursor", cursor) if isinstance(cursor, Mapping) else cursor
        q_cur = self._parse_cursor(raw_cur)
        with self._lock:
            head = self._store.snapshot()
            if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("Cannot pin cursor from a different or reset scene epoch", cursor=head.cursor)
            key = (int(q_cur.epoch), int(q_cur.revision))
            if is_ephem_hint or key in self._ephemeral_cursor_keys:
                return {
                    "pinned": False,
                    "cursor": self._cursor_dict(q_cur),
                    "label": str(label) if label is not None else None,
                    "cursor_kind": "ephemeral_substep",
                    "pinnable": False,
                    "reason": "ephemeral_substep_cursor_not_pinnable",
                    "pinned_count": len(self._pinned_cursors),
                    "max_pinned_cursors": self._max_pinned_cursors,
                }
            snap = self._store.snapshot_at(q_cur)
            if snap is None:
                raise RevisionConflict("Cannot pin cursor: snapshot has been evicted from SceneStore", cursor=head.cursor)
            if getattr(snap, "cursor_kind", None) == "ephemeral_substep":
                return {
                    "pinned": False,
                    "cursor": self._cursor_dict(q_cur),
                    "label": str(label) if label is not None else None,
                    "cursor_kind": "ephemeral_substep",
                    "pinnable": False,
                    "reason": "ephemeral_substep_cursor_not_pinnable",
                    "pinned_count": len(self._pinned_cursors),
                    "max_pinned_cursors": self._max_pinned_cursors,
                }
            if key in self._pinned_cursors:
                entry = self._pinned_cursors[key]
                if label is not None:
                    entry["label"] = str(label)
                    self._store.pin_snapshot(q_cur, label=label, max_pins=self._max_pinned_cursors)
                return {
                    "pinned": True,
                    "cursor": self._cursor_dict(q_cur),
                    "label": entry["label"],
                    "cursor_kind": "full_observation",
                    "pinnable": True,
                    "reason": "cursor_pinned",
                    "pinned_count": len(self._pinned_cursors),
                    "max_pinned_cursors": self._max_pinned_cursors,
                }
            if len(self._pinned_cursors) >= self._max_pinned_cursors:
                raise SceneCapacityError(
                    f"Pinned cursor limit ({self._max_pinned_cursors}) reached; unpin an existing cursor first",
                    cursor=head.cursor,
                )
            rgbd_key = self._find_rgbd_key_for_snapshot_locked(snap)
            if snap.semantic_views and rgbd_key is None:
                raise RevisionConflict(
                    "Cannot pin cursor: retained RGB-D views for this revision have already been evicted",
                    cursor=head.cursor,
                )
            cf_ver: int | None = None
            if snap.clearance_field_ref is not None:
                cand_ver = int(snap.clearance_field_ref.owner_version)
                if not self._clearance_field.pin_version(cand_ver):
                    raise RevisionConflict(
                        f"Cannot pin cursor: clearance field version {cand_ver} has already been evicted",
                        cursor=head.cursor,
                    )
                cf_ver = cand_ver
            try:
                self._store.pin_snapshot(q_cur, label=label, max_pins=self._max_pinned_cursors)
            except Exception:
                if cf_ver is not None:
                    self._clearance_field.unpin_version(cf_ver)
                raise
            self._pinned_cursors[key] = {
                "cursor": q_cur,
                "rgbd_key": rgbd_key,
                "clearance_version": cf_ver,
                "label": str(label) if label is not None else None,
            }
            return {
                "pinned": True,
                "cursor": self._cursor_dict(q_cur),
                "label": self._pinned_cursors[key]["label"],
                "cursor_kind": "full_observation",
                "pinnable": True,
                "reason": "cursor_pinned",
                "pinned_count": len(self._pinned_cursors),
                "max_pinned_cursors": self._max_pinned_cursors,
            }


    def unpin_cursor(self, cursor: SceneCursor | Mapping[str, Any]) -> dict[str, Any]:
        """Release a pinned milestone cursor so bounded eviction can reclaim it if needed."""
        q_cur = self._parse_cursor(cursor)
        with self._lock:
            head = self._store.snapshot()
            if q_cur.scene_id != head.cursor.scene_id:
                return {
                    "unpinned": False,
                    "cursor": self._cursor_dict(q_cur),
                    "head_cursor": self._cursor_dict(head.cursor),
                    "pinned_count": len(self._pinned_cursors),
                    "max_pinned_cursors": self._max_pinned_cursors,
                }
            key = (int(q_cur.epoch), int(q_cur.revision))
            entry = self._pinned_cursors.pop(key, None)
            if entry is not None:
                if entry.get("clearance_version") is not None:
                    self._clearance_field.unpin_version(int(entry["clearance_version"]))
                self._store.unpin_snapshot(q_cur)
                self._evict_rgbd_views_locked()
            return {
                "unpinned": entry is not None,
                "cursor": self._cursor_dict(q_cur),
                "head_cursor": self._cursor_dict(head.cursor),
                "pinned_count": len(self._pinned_cursors),
                "max_pinned_cursors": self._max_pinned_cursors,
            }


    def pinned_cursors(self) -> list[dict[str, Any]]:
        """List currently pinned milestone cursors in the active scene epoch."""
        with self._lock:
            return [
                {
                    "cursor": self._cursor_dict(entry["cursor"]),
                    "label": entry["label"],
                }
                for _, entry in sorted(self._pinned_cursors.items())
            ]


    def _lookup_rgbd_views_locked(self, cursor: SceneCursor) -> dict[str, Any] | None:
        epoch = int(cursor.epoch)
        rev = int(cursor.revision)
        direct = self._rgbd_views_by_cursor.get((epoch, rev))
        if direct is not None:
            return direct
        snap = self._store.snapshot_at(cursor)
        if snap is not None and snap.semantic_views:
            rgbd_key = self._find_rgbd_key_for_snapshot_locked(snap)
            if rgbd_key is None:
                return None
            return self._rgbd_views_by_cursor.get(rgbd_key)
        return None


    def rgbd_retention_stats(self) -> dict[str, Any]:
        """Return live RGB-D history retention budget, sharing, time-window, and eviction metrics."""
        with self._lock:
            obs_by_clk: dict[str, list[int]] = {}
            for m in self._rgbd_meta_by_cursor.values():
                clk = str(m[2]) if len(m) >= 3 else str(self._last_clock_id)
                obs_by_clk.setdefault(clk, []).append(int(m[0]))
            cur_clk_times = obs_by_clk.get(str(self._last_clock_id)) or (
                max(obs_by_clk.values(), key=len) if obs_by_clk else []
            )
            window_span = (max(cur_clk_times) - min(cur_clk_times)) if len(cur_clk_times) >= 2 else 0
            return {
                "retained_revisions": len(self._rgbd_views_by_cursor),
                "max_retained_revisions": int(self._max_retained_rgbd_revisions),
                "pinned_revisions": len(self._pinned_cursors),
                "max_pinned_cursors": int(self._max_pinned_cursors),
                "unique_buffers": len(self._rgbd_buf_pool),
                "retained_bytes": int(self._retained_rgbd_bytes),
                "max_retained_bytes": int(self._max_retained_rgbd_bytes),
                "retained_window_ns": int(window_span),
                "max_retained_window_ns": self._max_retained_rgbd_window_ns,
                "evicted_revisions": int(self._rgbd_evicted_revisions),
                "evicted_for_count": int(self._rgbd_evicted_for_count),
                "evicted_for_bytes": int(self._rgbd_evicted_for_bytes),
                "evicted_for_window": int(self._rgbd_evicted_for_window),
                "shared_observation_hits": int(self._rgbd_shared_hits),
                "total_stored_observations": int(self._rgbd_total_stored_obs),
                "archived_region_baselines": len(getattr(self._store, "_aux_region_cursor_baselines", ())),
            }


    def clearance_field_cache_stats(self) -> dict[str, Any]:
        """Return clearance-field selective invalidation, cache reuse, and snapshot retention metrics."""
        return self._clearance_field.cache_stats()


    def concurrency_stats(self) -> dict[str, int]:
        """Return multi-producer commit, rebase, conflict, and stale-drop counters."""
        with self._lock:
            return dict(self._concurrency_counters)


    @staticmethod
    def _obs_to_ray_view(cam_id: str, view: Any) -> CalibratedDepthRayView:
        rot = _ScipyRotation.from_quat(
            [
                float(view.camera_quaternion_wxyz[1]),
                float(view.camera_quaternion_wxyz[2]),
                float(view.camera_quaternion_wxyz[3]),
                float(view.camera_quaternion_wxyz[0]),
            ]
        ).as_matrix()
        if str(getattr(view, "camera_convention", "opencv")).lower() == "opengl":
            rot = rot @ np.diag([1.0, -1.0, -1.0])
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = rot
        T_wc[:3, 3] = np.asarray(view.camera_position_m, dtype=np.float64).reshape(3)
        eff_mask = view.valid_mask
        excl_mask = getattr(view, "exclude_mask", None)
        if excl_mask is not None:
            excl_bool = np.asarray(excl_mask, dtype=bool)
            eff_mask = (~excl_bool) if eff_mask is None else (np.asarray(eff_mask, dtype=bool) & (~excl_bool))
        return CalibratedDepthRayView(
            camera_id=str(cam_id),
            depth_m=np.asarray(view.depth_m, dtype=np.float64),
            intrinsics_3x3=np.asarray(view.intrinsics_matrix, dtype=np.float64).reshape(3, 3),
            world_from_camera_4x4=T_wc,
            min_depth_m=float(getattr(view, "min_depth_m", 0.04)),
            max_depth_m=float(getattr(view, "max_depth_m", 5.0)),
            valid_mask=eff_mask,
        )


    def _get_retained_record_for_snapshot_locked(self, snap: SpatialSnapshot) -> dict[str, Any] | None:
        head = self._store.snapshot()
        if snap.cursor.scene_id != head.cursor.scene_id or snap.cursor.epoch != head.cursor.epoch:
            return None
        if not snap.semantic_views:
            return None
        ep = int(snap.cursor.epoch)
        rev = int(snap.cursor.revision)
        candidates = sorted(
            (cap_rev for (c_ep, cap_rev) in self._rgbd_views_by_cursor.keys() if c_ep == ep and cap_rev <= rev),
            reverse=True,
        )
        if not candidates:
            return self._store.lookup_view_record_for_snapshot(snap)

        def _assemble_single(cap_rev: int) -> dict[str, Any] | None:
            key = (ep, cap_rev)
            views = self._rgbd_views_by_cursor.get(key)
            if not views:
                return None
            if not all(
                cid in views and getattr(views[cid], "observation_id", None) == sem.observation_id
                for cid, sem in snap.semantic_views.items()
            ):
                return None
            meta = self._rgbd_record_meta_by_cursor.get(key, {})
            vbufs = dict(meta.get("verified_depth", {}))
            depth_mm_map = {cid: vbuf.pixels for cid, vbuf in vbufs.items()}
            for cid, v in views.items():
                if cid not in depth_mm_map:
                    depth_mm_map[cid] = v.depth_mm
            return {
                "views": dict(views),
                "depth_mm": depth_mm_map,
                "verified_depth": vbufs,
                "publication_ns": dict(meta.get("publication_ns", {})),
                "supporting": dict(meta.get("supporting", {})),
                "reference_poses_xyz_m": dict(meta.get("reference_poses_xyz_m", {})),
                "updated_cameras": tuple(meta.get("updated_cameras", tuple(views.keys()))),
                "camera_stations": dict(meta.get("camera_stations", {})),
                "evidence_source": meta.get("evidence_source"),
            }

        fast = _assemble_single(candidates[0])
        if fast is not None:
            return fast

        merged_views: dict[str, Any] = {}
        merged_dmm: dict[str, Any] = {}
        merged_vbuf: dict[str, Any] = {}
        merged_pub: dict[str, int] = {}
        merged_supp: dict[str, Any] = {}
        merged_refs: dict[str, Any] = {}
        merged_cam_st: dict[str, Any] = {}
        merged_ev_src: str | None = None
        newest_meta = self._rgbd_record_meta_by_cursor.get((ep, candidates[0]), {})
        updated_cams = tuple(newest_meta.get("updated_cameras", ()))
        for cap_rev in candidates:
            key = (ep, cap_rev)
            e_views = self._rgbd_views_by_cursor.get(key, {})
            e_meta = self._rgbd_record_meta_by_cursor.get(key, {})
            if not merged_refs and e_meta.get("reference_poses_xyz_m"):
                merged_refs = dict(e_meta["reference_poses_xyz_m"])
            for cid, sem in snap.semantic_views.items():
                if cid in merged_views:
                    continue
                v = e_views.get(cid)
                if v is not None and getattr(v, "observation_id", None) == sem.observation_id:
                    merged_views[cid] = v
                    if merged_ev_src is None and e_meta.get("evidence_source") is not None:
                        merged_ev_src = str(e_meta["evidence_source"])
                    vbuf = e_meta.get("verified_depth", {}).get(cid)
                    if vbuf is not None:
                        merged_vbuf[cid] = vbuf
                        merged_dmm[cid] = vbuf.pixels
                    else:
                        merged_dmm[cid] = v.depth_mm
                    if cid in e_meta.get("publication_ns", {}):
                        merged_pub[cid] = e_meta["publication_ns"][cid]
                    if cid in e_meta.get("supporting", {}):
                        merged_supp[cid] = e_meta["supporting"][cid]
                    if cid in e_meta.get("camera_stations", {}):
                        merged_cam_st[cid] = e_meta["camera_stations"][cid]
            if len(merged_views) == len(snap.semantic_views):
                break
        if not merged_views:
            return self._store.lookup_view_record_for_snapshot(snap)
        return {
            "views": merged_views,
            "depth_mm": merged_dmm,
            "verified_depth": merged_vbuf,
            "publication_ns": merged_pub,
            "supporting": merged_supp,
            "reference_poses_xyz_m": merged_refs,
            "updated_cameras": updated_cams or tuple(merged_views.keys()),
            "camera_stations": merged_cam_st,
            "evidence_source": merged_ev_src,
        }


    def get_retained_record_for_snapshot(self, snap: SpatialSnapshot) -> dict[str, Any] | None:
        """Return retained calibrated RGB-D views and pinned ``VerifiedDepthBuffer``s for ``snap``."""
        with self._lock:
            return self._get_retained_record_for_snapshot_locked(snap)


    def register_external_rgbd_views(
        self,
        cursor: SceneCursor,
        views: Mapping[str, Any],
        *,
        verified_depth: Mapping[str, VerifiedDepthBuffer],
        publication_ns: Mapping[str, int],
        supporting: Mapping[str, Any],
        reference_poses_xyz_m: Mapping[str, Any] | None = None,
        updated_cameras: Sequence[str] = (),
        camera_stations: Mapping[str, Any] | None = None,
        observation_ns: int | None = None,
        evidence_source: str | None = None,
    ) -> None:
        """Register calibrated RGB-D views committed through a shared ``SpatialRelationEvaluator`` into the single pool."""
        # Precompute coarse content signatures outside `_lock` so both write paths share the exact same byte-budgeted pool.
        prepped: list[dict[str, Any]] = []
        for cid, v in views.items():
            rgb_u8 = np.asarray(v.rgb, dtype=np.uint8)
            depth_f32 = np.asarray(v.depth_m, dtype=np.float32)
            vm_b = np.asarray(v.valid_mask, dtype=np.bool_) if getattr(v, "valid_mask", None) is not None else None
            em_b = np.asarray(v.exclude_mask, dtype=np.bool_) if getattr(v, "exclude_mask", None) is not None else None
            sig = _rgbd_buffer_sample_sig(rgb_u8, depth_f32, vm_b, em_b)
            vbuf_in = verified_depth.get(cid)
            prepped.append(
                {
                    "cid": str(cid),
                    "view": v,
                    "rgb_u8": rgb_u8,
                    "depth_f32": depth_f32,
                    "vm_b": vm_b,
                    "em_b": em_b,
                    "sig": sig,
                    "mm_bytes": getattr(vbuf_in, "_data", None) if vbuf_in is not None else None,
                    "mm_sha": getattr(vbuf_in, "depth_mm_sha256", None) if vbuf_in is not None else None,
                }
            )

        with self._lock:
            head = self._store.snapshot()
            if cursor.scene_id != head.cursor.scene_id or cursor.epoch != head.cursor.epoch:
                return
            obs_ns_val = int(observation_ns) if observation_ns is not None else int(self._last_obs_ns)
            pooled_views: dict[str, Any] = {}
            pooled_buf_ids: dict[str, int] = {}
            pooled_vbufs: dict[str, VerifiedDepthBuffer] = {}
            try:
                for item in prepped:
                    cid = item["cid"]
                    v = item["view"]
                    obs_obj, bid, vbuf = self._dedup_pin_rgbd_view_locked(
                        camera_id=cid,
                        observation_id=str(v.observation_id),
                        rgb_u8=item["rgb_u8"],
                        depth_f32=item["depth_f32"],
                        intrinsics_3x3=np.asarray(v.intrinsics_matrix, dtype=np.float64),
                        camera_position_m=tuple(float(x) for x in v.camera_position_m[:3]),
                        camera_quaternion_wxyz=tuple(float(x) for x in v.camera_quaternion_wxyz[:4]),
                        sensor_clock_id=str(v.sensor_clock_id),
                        observation_ns=int(v.observation_ns),
                        valid_mask=item["vm_b"],
                        exclude_mask=item["em_b"],
                        camera_role=str(getattr(v, "camera_role", "fixed_world")),
                        camera_convention=str(getattr(v, "camera_convention", "opencv")),
                        min_depth_m=float(getattr(v, "min_depth_m", 0.04)),
                        max_depth_m=float(getattr(v, "max_depth_m", 2.60)),
                        far_plane_is_free_space=bool(getattr(v, "far_plane_is_free_space", False)),
                        precomputed_sig=item["sig"],
                        precomputed_depth_mm_bytes=item["mm_bytes"],
                        precomputed_depth_mm_sha256=item["mm_sha"],
                    )
                    pooled_views[cid] = obs_obj
                    pooled_buf_ids[cid] = bid
                    pooled_vbufs[cid] = vbuf
            except Exception:
                self._release_buf_ids_locked(pooled_buf_ids)
                raise
            record_meta = {
                "verified_depth": pooled_vbufs,
                "publication_ns": dict(publication_ns),
                "supporting": dict(supporting),
                "reference_poses_xyz_m": dict(reference_poses_xyz_m or {}),
                "updated_cameras": tuple(updated_cameras) if updated_cameras else tuple(pooled_views.keys()),
                "camera_stations": dict(camera_stations or {}),
                "evidence_source": str(evidence_source) if evidence_source is not None else None,
            }
            self._store_rgbd_views_locked(
                cursor,
                pooled_views,
                observation_ns=obs_ns_val,
                buf_ids=pooled_buf_ids,
                record_meta=record_meta,
            )
            self._last_camera_views = dict(pooled_views)
            self._last_ray_views = [self._obs_to_ray_view(cid, v) for cid, v in pooled_views.items()]
            self._last_volumetric_views = self._to_volumetric_views(pooled_views) or []


    def _ray_views_for_snapshot_locked(self, snap: SpatialSnapshot) -> list[CalibratedDepthRayView] | None:
        head = self._store.snapshot()
        if snap.cursor == head.cursor and self._last_ray_views:
            return list(self._last_ray_views)
        if not snap.semantic_views:
            return []
        rec = self._get_retained_record_for_snapshot_locked(snap)
        if rec is None or not rec.get("views"):
            return None
        return [self._obs_to_ray_view(cid, v) for cid, v in rec["views"].items()]


    def resolve_clearance_field_for_cursor(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> tuple[VolumetricClearanceField | None, int | None]:
        """Return ``(clearance_field, version)`` for ``cursor`` if enabled and retained, else ``(None, None)``."""
        with self._lock:
            head = self._store.snapshot()
            if cursor is not None:
                q_cur = (
                    cursor
                    if isinstance(cursor, SceneCursor)
                    else SceneCursor(str(cursor["scene_id"]), int(cursor["epoch"]), int(cursor["revision"]))
                )
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    return (None, None)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    return (None, None)
            else:
                snap = head
            if snap.clearance_field_ref is not None:
                ver = int(snap.clearance_field_ref.owner_version)
                if self._clearance_field.has_version(ver):
                    return (self._clearance_field, ver)
                return (None, None)
            return (None, None)

    @staticmethod
    def _is_auto_generated_entity_id(entity_id: str) -> bool:
        """Return True iff ``entity_id`` is an auto-assigned cluster/residual ID (``obj_<N>`` or ``res_<N>``)."""
        s = str(entity_id)
        return (s.startswith("obj_") and s[4:].isdigit()) or (s.startswith("res_") and s[4:].isdigit())

    def _compact_auto_entities_locked(
        self,
        cur_head: Any,
        *,
        entity_states_3d: Mapping[str, Any] | None,
        replace_entity_states_3d: bool,
        entity_lifecycles: Mapping[str, EntityLifecycleRecord] | None,
        entity_tracks_4d: Mapping[str, Any] | None,
        relation_edges: Sequence[Any] | None = None,
    ) -> tuple[
        Mapping[str, Any] | None,
        bool,
        Mapping[str, EntityLifecycleRecord] | None,
        bool,
        Mapping[str, Any] | None,
        bool,
        tuple[Any, ...] | None,
        tuple[str, ...],
    ]:
        """Deterministically LRU-evict stale unbound auto-entities before ``commit_bundle`` exceeds ``max_entities``.

        Strictly protects all user-named entities, user-bound entities, held entities, fixture/receptacle-linked
        entities, and currently visible in-FOV entities. Caller must hold ``self._lock`` and execute
        ``self._tracker_4d.evict_entities(evicted)`` under ``self._tracking_lock`` outside ``self._lock``.
        """
        cap = int(self._store.max_entities)
        eff_states: dict[str, Any] = (
            dict(entity_states_3d or {})
            if replace_entity_states_3d
            else {**dict(cur_head.entity_states_3d), **dict(entity_states_3d or {})}
        )
        eff_lc: dict[str, EntityLifecycleRecord] = {**dict(cur_head.entity_lifecycles), **dict(entity_lifecycles or {})}
        eff_tracks: dict[str, Any] = {**dict(cur_head.entity_tracks_4d), **dict(entity_tracks_4d or {})}

        if len(eff_states) <= cap and len(eff_lc) <= cap and len(eff_tracks) <= cap:
            return (
                entity_states_3d,
                replace_entity_states_3d,
                entity_lifecycles,
                False,
                entity_tracks_4d,
                False,
                tuple(relation_edges) if relation_edges is not None else None,
                (),
            )

        protected: set[str] = set()
        protected.update(str(k) for k in self._store._aux_bound_entities.keys())
        protected.update(str(k) for k in self._store._aux_revolute_baselines.keys())
        protected.update(str(k) for k in self._store._aux_prismatic_baselines.keys())
        protected.update(str(k) for k in self._store._aux_receptacles.keys())
        for rec_m in list(self._store._aux_receptacles.values()):
            src_eid = getattr(rec_m, "source_entity_id", None)
            if src_eid:
                protected.add(str(src_eid))
        for anc in cur_head.affordance_anchors.values():
            anc_eid = getattr(anc, "entity_id", None)
            if anc_eid:
                protected.add(str(anc_eid))

        all_ids = set(eff_states.keys()) | set(eff_lc.keys()) | set(eff_tracks.keys())
        for eid in all_ids:
            if not self._is_auto_generated_entity_id(eid):
                protected.add(eid)
                continue
            lc = eff_lc.get(eid)
            if lc is not None:
                if lc.state == "held_by_effector" or lc.effector_id is not None:
                    protected.add(eid)
                    continue
                if (
                    lc.state in ("in_fov_verified", "relocated_verified", "post_release_settling")
                    and lc.fov_status == "in_fov"
                    and int(lc.age_revisions) == 0
                ):
                    protected.add(eid)
                    continue
            st = eff_states.get(eid)
            if st is not None:
                vis = str(getattr(st, "visibility", "")).lower()
                if vis in ("held", "verified", "partial"):
                    protected.add(eid)
                    continue

        def _evict_sort_key(eid: str) -> tuple[int, int, str]:
            st = eff_states.get(eid)
            lc = eff_lc.get(eid)
            tr = eff_tracks.get(eid)
            vis = str(getattr(st, "visibility", "")).lower() if st is not None else ""
            lc_state = str(lc.state).lower() if lc is not None else ""
            lc_fov = str(lc.fov_status).lower() if lc is not None else ""
            if st is None or lc_state in ("absent", "lost", "missing", "disappeared"):
                prio = 0
            elif vis == "out_of_fov" or lc_fov == "out_of_fov" or lc_state in ("out_of_fov_stale", "out_of_fov"):
                prio = 1
            elif vis in ("occluded", "unknown") or lc_state in ("occluded", "occluded_unknown"):
                prio = 2
            else:
                prio = 3
            revs: list[int] = []
            if st is not None and getattr(st, "last_verified_cursor", None) is not None:
                revs.append(int(st.last_verified_cursor.revision))
            if lc is not None and lc.last_verified_cursor is not None:
                revs.append(int(lc.last_verified_cursor.revision))
            if tr is not None and getattr(tr, "samples", None):
                revs.append(int(tr.samples[-1].revision))
            last_rev = max(revs) if revs else -1
            return (prio, last_rev, eid)

        candidates = sorted(
            (eid for eid in all_ids if eid not in protected and self._is_auto_generated_entity_id(eid)),
            key=_evict_sort_key,
        )
        evicted: list[str] = []
        for eid in candidates:
            if len(eff_states) <= cap and len(eff_lc) <= cap and len(eff_tracks) <= cap:
                break
            removed_any = False
            if eff_states.pop(eid, None) is not None:
                removed_any = True
            if eff_lc.pop(eid, None) is not None:
                removed_any = True
            if eff_tracks.pop(eid, None) is not None:
                removed_any = True
            if removed_any:
                evicted.append(eid)

        if not evicted:
            return (
                entity_states_3d,
                replace_entity_states_3d,
                entity_lifecycles,
                False,
                entity_tracks_4d,
                False,
                tuple(relation_edges) if relation_edges is not None else None,
                (),
            )

        evicted_set = set(evicted)
        out_edges: tuple[Any, ...] | None = None
        if relation_edges is not None:
            out_edges = tuple(
                e
                for e in relation_edges
                if str(getattr(e, "subject_id", "")) not in evicted_set
                and str(getattr(e, "object_id", "")) not in evicted_set
            )
        return (
            eff_states,
            True,
            eff_lc,
            True,
            eff_tracks,
            True,
            out_edges,
            tuple(evicted),
        )

    def _apply_evicted_auto_entities_locked(self, evicted_ids: Sequence[str]) -> None:
        """Apply runtime-cache eviction side effects strictly AFTER SceneStore.commit_bundle succeeds."""
        if not evicted_ids:
            return
        for eid in evicted_ids:
            self._published_entity_xyz.pop(eid, None)
            self._entity_measured_primitives.pop(eid, None)
        self._concurrency_counters["evicted_auto_entities"] = (
            int(self._concurrency_counters.get("evicted_auto_entities", 0)) + len(evicted_ids)
        )

