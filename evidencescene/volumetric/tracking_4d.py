"""True 4D cross-time entity tracking & physical event stream (EvidenceScene v4 Pillar 4).

Implements ``TrackSample4D``, ``DynamicEvent4D``, ``EntityTrack4D``, ``IntruderAlert4D``,
``TrackingStepReceipt``, and ``DynamicTracker4D`` for single-transaction integration with
``SceneStore`` Schema v2:
- Fast-path ROI-cropped calibrated RGB-D tracking (CPU p50 <= 4.0 ms) with bounded sample
  and event ring buffers.
- Post-release roll / slip detection (``post_release_motion``) and settled certification
  (``post_release_settled`` only after >= 2 consecutive low-speed observations).
- Mid-flight drop detection (``mid_flight_drop``) while ``held_by_effector`` via positive
  depth-ray free-space carving inside the effector ROI + workspace re-acquisition.
- Strict occlusion re-entry anti-aliasing (``occlusion_reentry``): requires BOTH Lab
  appearance similarity >= 0.60 AND 3D OBB geometry similarity >= 0.60 so foreign objects
  at an occluded entity's prior location can NEVER hijack its entity ID.
- Dynamic foreground intruder detection (``intruder_interference``) outside tracked entities.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.volumetric.geometry_ops import _is_underside_gap_observed_free
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    HeightDistribution3D,
    ObjectState3D,
    OrientedBox3D,
    _cursor_to_dict,
    _fast_lab_signature,
    _lab_similarity,
)

from evidencescene.volumetric.track_geometry import (
    expected_footprint_robot_masked_fraction,
    obb_geometry_similarity,
)

from evidencescene.volumetric.track_roi_cluster import (
    _ensure_cluster_lab,
    _extract_roi_cluster,
    _resolve_grounded_z_lo,
    _scan_workspace_clusters,
)

DYNAMIC_EVENT_KINDS = frozenset(
    {
        "post_release_motion",
        "post_release_settled",
        "mid_flight_drop",
        "planar_displacement",
        "occlusion_reentry",
        "intruder_interference",
        "external_perturbation",
    }
)


@dataclass(frozen=True)
class TrackSample4D:
    """One timestamped state sample in an entity's bounded 4D trajectory."""

    revision: int
    observation_ns: int | None
    sensor_clock_id: str | None
    centroid_xyz_m: tuple[float, float, float]
    velocity_xyz_mps: tuple[float, float, float] | None
    obb_extents_xyz_m: tuple[float, float, float] | None
    lifecycle_state: str
    observing_camera_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": int(self.revision),
            "observation_ns": int(self.observation_ns) if self.observation_ns is not None else None,
            "sensor_clock_id": self.sensor_clock_id,
            "centroid_xyz_m": [round(float(v), 5) for v in self.centroid_xyz_m],
            "velocity_xyz_mps": (
                [round(float(v), 5) for v in self.velocity_xyz_mps]
                if self.velocity_xyz_mps is not None
                else None
            ),
            "obb_extents_xyz_m": (
                [round(float(v), 5) for v in self.obb_extents_xyz_m]
                if self.obb_extents_xyz_m is not None
                else None
            ),
            "lifecycle_state": str(self.lifecycle_state),
            "observing_camera_id": self.observing_camera_id,
        }


@dataclass(frozen=True)
class DynamicEvent4D:
    """Typed cross-time physical event emitted into SceneStore history."""

    event_id: str
    entity_id: str
    kind: str
    cursor: Any
    observation_ns: int | None
    displacement_m: float | None
    speed_mps: float | None
    location_xyz_m: tuple[float, float, float] | None
    reason: str
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.kind not in DYNAMIC_EVENT_KINDS:
            raise ValueError(f"Invalid DynamicEvent4D kind {self.kind!r}; expected one of {sorted(DYNAMIC_EVENT_KINDS)}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "entity_id": self.entity_id,
            "kind": self.kind,
            "cursor": _cursor_to_dict(self.cursor),
            "observation_ns": int(self.observation_ns) if self.observation_ns is not None else None,
            "displacement_m": round(float(self.displacement_m), 5) if self.displacement_m is not None else None,
            "speed_mps": round(float(self.speed_mps), 5) if self.speed_mps is not None else None,
            "location_xyz_m": [round(float(v), 5) for v in self.location_xyz_m] if self.location_xyz_m is not None else None,
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class EntityTrack4D:
    """Authoritative 4D entity track stored inside SpatialSnapshot."""

    entity_id: str
    samples: tuple[TrackSample4D, ...]
    current_velocity_xyz_mps: tuple[float, float, float] | None
    is_settling: bool
    recent_events: tuple[DynamicEvent4D, ...]
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "samples": [s.to_dict() for s in self.samples],
            "current_velocity_xyz_mps": (
                [round(float(v), 5) for v in self.current_velocity_xyz_mps]
                if self.current_velocity_xyz_mps is not None
                else None
            ),
            "is_settling": bool(self.is_settling),
            "recent_events": [e.to_dict() for e in self.recent_events],
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class IntruderAlert4D:
    """Structured dynamic foreground intrusion receipt for one tracking step."""

    detected: bool
    intruders: tuple[Mapping[str, Any], ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": bool(self.detected),
            "intruders": [dict(item) for item in self.intruders],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TrackingStepReceipt:
    """Receipt returned by ``EvidenceSceneRuntime.track_step``."""

    cursor: Any
    tracks: Mapping[str, EntityTrack4D]
    events: tuple[DynamicEvent4D, ...]
    intruder_verdict: IntruderAlert4D
    latency_ms: float
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", MappingProxyType(dict(self.tracks)))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": _cursor_to_dict(self.cursor),
            "tracks": {eid: tr.to_dict() for eid, tr in self.tracks.items()},
            "events": [e.to_dict() for e in self.events],
            "intruder_verdict": self.intruder_verdict.to_dict(),
            "latency_ms": round(float(self.latency_ms), 4),
            "metrics": dict(self.metrics),
        }







@dataclass
class _EntityTrackMemory:
    """Internal per-entity signature & settling state (kept strictly inside tracker)."""

    entity_id: str
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    extents_xyz_m: tuple[float, float, float]
    support_plane_z_m: float
    last_centroid_xyz_m: tuple[float, float, float]
    release_anchor_xyz_m: tuple[float, float, float] | None = None
    consecutive_still_steps: int = 0
    was_occluded_or_oof: bool = False
    observed_ticks: int = 0
    pending_mobile_centroid_xyz_m: tuple[float, float, float] | None = None
    mobile_disp_streak: int = 0
    mobile_reentry_streak: int = 0










class DynamicTracker4D:
    """Persistent cross-time 4D entity tracker wired directly into ``EvidenceSceneRuntime`` / ``SceneStore``."""

    def __init__(
        self,
        *,
        max_samples_per_track: int = 64,
        max_events_per_track: int = 16,
        min_reentry_lab_similarity: float = 0.60,
        min_reentry_geometry_similarity: float = 0.60,
        post_release_disp_threshold_m: float = 0.015,
        post_release_speed_threshold_mps: float = 0.030,
        settle_speed_threshold_mps: float = 0.008,
        settle_consecutive_frames: int = 2,
        mobile_border_margin_frac: float = 0.12,
        mobile_event_persistence_frames: int = 2,
    ) -> None:
        self.max_samples_per_track = max(4, int(max_samples_per_track))
        self.max_events_per_track = max(4, int(max_events_per_track))
        self.min_reentry_lab_similarity = float(min_reentry_lab_similarity)
        self.min_reentry_geometry_similarity = float(min_reentry_geometry_similarity)
        self.post_release_disp_threshold_m = float(post_release_disp_threshold_m)
        self.post_release_speed_threshold_mps = float(post_release_speed_threshold_mps)
        self.settle_speed_threshold_mps = float(settle_speed_threshold_mps)
        self.settle_consecutive_frames = max(2, int(settle_consecutive_frames))
        self.mobile_border_margin_frac = float(np.clip(mobile_border_margin_frac, 0.02, 0.30))
        self.mobile_event_persistence_frames = max(2, int(mobile_event_persistence_frames))
        self._memory: dict[str, _EntityTrackMemory] = {}
        self._static_bg_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        self._bg_seeded: bool = False
        self._event_seq = 0
        self._prev_cam_poses: dict[str, np.ndarray] = {}
        self._pending_mobile_intruders: list[tuple[np.ndarray, int]] = []

    def reset(self) -> None:
        self._memory.clear()
        self._static_bg_boxes.clear()
        self._bg_seeded = False
        self._event_seq = 0
        self._prev_cam_poses.clear()
        self._pending_mobile_intruders.clear()

    def evict_entities(self, entity_ids: Sequence[str]) -> int:
        """Remove evicted stale auto-entity memories so tracker state stays bounded across mobile episodes."""
        removed = 0
        for eid in entity_ids:
            if self._memory.pop(str(eid), None) is not None:
                removed += 1
        return removed

    def _classify_mobile_cameras(self, views: Sequence[CalibratedViewAdapter]) -> frozenset[str]:
        """Identify wrist/eye-in-hand views and any camera whose extrinsics moved since the prior tick."""
        mobile: set[str] = set()
        for view in views:
            if getattr(view, "is_mobile_wrist", False):
                mobile.add(view.camera_id)
                continue
            prev_T = self._prev_cam_poses.get(view.camera_id)
            if prev_T is not None:
                cur_T = view.world_from_camera_4x4
                dt = float(np.linalg.norm(cur_T[:3, 3] - prev_T[:3, 3]))
                dR = float(np.linalg.norm(cur_T[:3, :3] - prev_T[:3, :3]))
                if dt > 0.005 or dR > 0.025:
                    mobile.add(view.camera_id)
        return frozenset(mobile)

    @property
    def background_seeded(self) -> bool:
        return bool(self._bg_seeded)

    def seed_static_background(
        self,
        views: Sequence[CalibratedViewAdapter],
        *,
        support_plane_z_m: float = 0.0,
        overwrite: bool = False,
        precomputed_ws_clusters: list[dict[str, Any]] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Seed static non-tracked background clusters so >max_entities/unmasked static fixtures never trigger false intruders."""
        from evidencescene.volumetric.clearance_field import normalize_world_capsules

        norm_rcaps = normalize_world_capsules(robot_link_capsules_world)
        ws_clusters = (
            list(precomputed_ws_clusters)
            if precomputed_ws_clusters is not None
            else _scan_workspace_clusters(
                views,
                support_plane_z_m,
                stride=4,
                robot_link_capsules_world=norm_rcaps,
                mobile_camera_ids=self._classify_mobile_cameras(views),
                border_margin_frac=self.mobile_border_margin_frac,
            )
        )
        if self._bg_seeded and not overwrite:
            return ws_clusters
        if overwrite:
            self._static_bg_boxes.clear()
        known_boxes = [
            (
                np.asarray(mem.last_centroid_xyz_m, dtype=np.float64),
                np.asarray(mem.extents_xyz_m, dtype=np.float64),
            )
            for mem in self._memory.values()
        ]
        for cand in ws_clusters:
            c_pos = np.asarray(cand["centroid_xyz_m"], dtype=np.float64)
            c_ext = np.asarray(cand["extents_xyz_m"], dtype=np.float64)
            if float(np.max(c_ext)) > 0.35:
                continue
            overlaps_known = False
            for kc, ke in known_boxes:
                hx = max(0.08, 0.5 * float(ke[0]) + 0.055)
                hy = max(0.08, 0.5 * float(ke[1]) + 0.055)
                if abs(float(c_pos[0] - kc[0])) <= hx and abs(float(c_pos[1] - kc[1])) <= hy:
                    overlaps_known = True
                    break
            if not overlaps_known:
                self._static_bg_boxes.append((c_pos, c_ext))
        self._bg_seeded = True
        return ws_clusters

    def _next_event_id(self, entity_id: str, kind: str) -> str:
        self._event_seq += 1
        return f"ev4d_{self._event_seq}_{entity_id}_{kind}"

    def sync_from_entity_states(
        self,
        entity_states_3d: Mapping[str, ObjectState3D],
        *,
        support_plane_z_m: float = 0.0,
    ) -> None:
        """Seed or refresh tracking signatures from committed Pillar 1 ``ObjectState3D`` entities."""
        for eid, st in entity_states_3d.items():
            if not hasattr(st, "obb") or not hasattr(st, "mean_lab"):
                continue
            mem = self._memory.get(eid)
            if st.visibility not in ("verified", "partial"):
                if mem is not None and st.visibility in ("occluded", "out_of_fov"):
                    mem.was_occluded_or_oof = True
                continue
            local_sup_z = (
                float(st.height.support_plane_z_m)
                if (hasattr(st, "height") and st.height is not None and getattr(st.height, "support_plane_z_m", None) is not None)
                else float(support_plane_z_m)
            )
            if mem is None:
                self._memory[eid] = _EntityTrackMemory(
                    entity_id=eid,
                    mean_lab=tuple(float(v) for v in st.mean_lab),
                    lab_hist=tuple(float(v) for v in st.lab_hist),
                    extents_xyz_m=tuple(float(v) for v in st.obb.extents_xyz_m),
                    support_plane_z_m=local_sup_z,
                    last_centroid_xyz_m=tuple(float(v) for v in st.obb.center_xyz_m),
                )
            else:
                if mem.release_anchor_xyz_m is None:
                    mem.last_centroid_xyz_m = tuple(float(v) for v in st.obb.center_xyz_m)
                mem.support_plane_z_m = local_sup_z

    def notify_released(
        self,
        entity_id: str,
        anchor_xyz_m: Sequence[float] | None = None,
    ) -> None:
        """Mark an entity as entering post-release settling monitoring."""
        mem = self._memory.get(str(entity_id))
        if mem is not None:
            if anchor_xyz_m is not None:
                arr = np.asarray(anchor_xyz_m, dtype=np.float64).reshape(3)
                mem.release_anchor_xyz_m = (float(arr[0]), float(arr[1]), float(arr[2]))
                mem.last_centroid_xyz_m = mem.release_anchor_xyz_m
            else:
                mem.release_anchor_xyz_m = mem.last_centroid_xyz_m
            mem.consecutive_still_steps = 0

    def step(
        self,
        views: Sequence[CalibratedViewAdapter],
        *,
        next_cursor: Any,
        observation_ns: int | None,
        sensor_clock_id: str | None,
        prev_tracks: Mapping[str, EntityTrack4D],
        prev_states_3d: Mapping[str, ObjectState3D],
        prev_lifecycles: Mapping[str, Any],
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str | tuple[str, str], np.ndarray | Sequence[float]] | None = None,
        detect_intruders: bool = True,
        support_plane_z_m: float = 0.0,
        precomputed_ws_clusters: list[dict[str, Any]] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        fast_mode: bool = False,
        roi_radius_m: float | None = None,
        stride: int = 1,
        fresh_entity_states_3d: Mapping[str, ObjectState3D] | None = None,
    ) -> dict[str, Any]:
        """Run one fast-path 4D tracking tick, returning atomic updates for ``SceneStore.commit_bundle``."""
        t0 = time.perf_counter()
        from evidencescene.volumetric.clearance_field import mask_points_in_world_capsules, normalize_world_capsules

        norm_rcaps = normalize_world_capsules(robot_link_capsules_world)
        self.sync_from_entity_states(prev_states_3d, support_plane_z_m=support_plane_z_m)

        # Determine target entity set
        if entity_ids is not None:
            target_eids = [str(e) for e in entity_ids]
        else:
            target_eids = list(
                dict.fromkeys(
                    [
                        *prev_states_3d.keys(),
                        *prev_tracks.keys(),
                        *prev_lifecycles.keys(),
                    ]
                )
            )

        # Parse effector 3D positions (owner-qualified (robot_id, effector_id) vs legacy flat effector_id)
        eff_xyz_by_owner: dict[tuple[str, str], np.ndarray] = {}
        eff_xyz_flat: dict[str, np.ndarray] = {}
        if effector_poses_world:
            for eff_key, pose in effector_poses_world.items():
                arr = np.asarray(pose, dtype=np.float64)
                xyz = arr[:3, 3].copy() if arr.shape == (4, 4) else (arr.reshape(3).copy() if arr.size == 3 else None)
                if xyz is None:
                    continue
                if isinstance(eff_key, tuple) and len(eff_key) == 2:
                    eff_xyz_by_owner[(str(eff_key[0]), str(eff_key[1]))] = xyz
                else:
                    eff_xyz_flat[str(eff_key)] = xyz

        updated_tracks: dict[str, EntityTrack4D] = dict(prev_tracks)
        updated_states_3d: dict[str, ObjectState3D] = dict(prev_states_3d)
        lifecycle_updates: dict[str, dict[str, Any]] = {}
        step_events: list[DynamicEvent4D] = []
        mobile_cam_ids = self._classify_mobile_cameras(views)
        views_by_id = {v.camera_id: v for v in views}
        ws_clusters_cache: list[dict[str, Any]] | None = (
            list(precomputed_ws_clusters) if precomputed_ws_clusters is not None else None
        )

        def _get_ws_clusters() -> list[dict[str, Any]]:
            nonlocal ws_clusters_cache
            if ws_clusters_cache is None:
                ws_clusters_cache = _scan_workspace_clusters(
                    views,
                    support_plane_z_m,
                    stride=4,
                    robot_link_capsules_world=norm_rcaps,
                    mobile_camera_ids=mobile_cam_ids,
                    border_margin_frac=self.mobile_border_margin_frac,
                )
            return ws_clusters_cache

        for eid in target_eids:
            prev_tr = prev_tracks.get(eid)
            prev_st = prev_states_3d.get(eid)
            prev_lc = prev_lifecycles.get(eid)
            mem = self._memory.get(eid)

            # Initialize memory from ObjectState3D (e.g. newly promoted residual via bind_entity) or lifecycle
            if mem is None and prev_st is not None and hasattr(prev_st, "obb"):
                self.sync_from_entity_states({eid: prev_st}, support_plane_z_m=support_plane_z_m)
                mem = self._memory.get(eid)
            if mem is None:
                if prev_lc is not None and getattr(prev_lc, "world_xyz_m", None) is not None:
                    c0 = tuple(float(v) for v in prev_lc.world_xyz_m)
                    mem = _EntityTrackMemory(
                        entity_id=eid,
                        mean_lab=(128.0, 128.0, 128.0),
                        lab_hist=tuple(0.0 for _ in range(24)),
                        extents_xyz_m=(0.06, 0.06, 0.06),
                        support_plane_z_m=float(support_plane_z_m),
                        last_centroid_xyz_m=c0,
                    )
                    self._memory[eid] = mem
                else:
                    continue

            prev_samples = list(prev_tr.samples) if prev_tr is not None else []
            prev_events = list(prev_tr.recent_events) if prev_tr is not None else []
            prev_lc_state = str(getattr(prev_lc, "state", "in_fov_verified")) if prev_lc is not None else "in_fov_verified"
            is_settling = bool(prev_tr.is_settling) if prev_tr is not None else (prev_lc_state == "post_release_settling")
            if prev_lc_state == "post_release_settling" and not is_settling:
                is_settling = True
                if mem.release_anchor_xyz_m is None:
                    mem.release_anchor_xyz_m = mem.last_centroid_xyz_m

            prev_sample = prev_samples[-1] if prev_samples else None
            if is_settling and mem.release_anchor_xyz_m is not None and prev_sample is None:
                prev_c_arr = np.asarray(mem.release_anchor_xyz_m, dtype=np.float64)
            elif prev_sample is not None:
                prev_c_arr = np.asarray(prev_sample.centroid_xyz_m, dtype=np.float64)
            else:
                prev_c_arr = np.asarray(mem.last_centroid_xyz_m, dtype=np.float64)
            dt_s = 1.0 / 30.0
            if (
                prev_sample is not None
                and observation_ns is not None
                and prev_sample.observation_ns is not None
                and observation_ns > prev_sample.observation_ns
            ):
                dt_s = max(1e-3, float(observation_ns - prev_sample.observation_ns) * 1e-9)

            ent_events: list[DynamicEvent4D] = []

            # --- BRANCH A: Held by effector -> Mid-flight drop detection ---
            if prev_lc_state == "held_by_effector":
                eff_id = getattr(prev_lc, "effector_id", None) if prev_lc is not None else None
                lc_metrics = getattr(prev_lc, "metrics", None) if prev_lc is not None else None
                holder_rid = str(lc_metrics.get("robot_id") or "default") if isinstance(lc_metrics, Mapping) else "default"
                eff_pos: np.ndarray | None = None
                if eff_id is not None:
                    eff_pos = eff_xyz_by_owner.get((holder_rid, str(eff_id)))
                    if eff_pos is None and not eff_xyz_by_owner and holder_rid == "default":
                        eff_pos = eff_xyz_flat.get(str(eff_id))
                elif not eff_xyz_by_owner and holder_rid == "default" and len(eff_xyz_flat) == 1:
                    eff_pos = next(iter(eff_xyz_flat.values()))
                if eff_pos is None:
                    # Owner effector pose was not supplied on this tick; never probe another robot/arm or stale pose.
                    continue
                r_eff = max(0.065, 0.90 * float(np.linalg.norm(mem.extents_xyz_m[:2])))
                eff_roi = _extract_roi_cluster(
                    views,
                    eff_pos,
                    min(r_eff, float(roi_radius_m)) if roi_radius_m is not None else r_eff,
                    support_plane_z_m,
                    min_height_above_support_m=0.015,
                    robot_link_capsules_world=norm_rcaps,
                    min_stride=max(1, int(stride)) if fast_mode else 1,
                )
                in_hand_ok = False
                if eff_roi["status"] == "cluster":
                    ls = _lab_similarity(mem.mean_lab, mem.lab_hist, eff_roi["mean_lab"], eff_roi["lab_hist"])
                    if ls >= 0.45 or not any(mem.lab_hist):
                        in_hand_ok = True

                if in_hand_ok:
                    c_now = eff_roi["centroid_xyz_m"]
                    vel = tuple(float(v) for v in ((np.asarray(c_now) - prev_c_arr) / dt_s))
                    mem.last_centroid_xyz_m = c_now
                    sample = TrackSample4D(
                        revision=int(next_cursor.revision),
                        observation_ns=observation_ns,
                        sensor_clock_id=sensor_clock_id,
                        centroid_xyz_m=c_now,
                        velocity_xyz_mps=vel,
                        obb_extents_xyz_m=mem.extents_xyz_m,
                        lifecycle_state="held_by_effector",
                        observing_camera_id=eff_roi["vis_cams"][0] if eff_roi["vis_cams"] else None,
                    )
                    prev_samples.append(sample)
                    updated_tracks[eid] = EntityTrack4D(
                        entity_id=eid,
                        samples=tuple(prev_samples[-self.max_samples_per_track :]),
                        current_velocity_xyz_mps=vel,
                        is_settling=False,
                        recent_events=tuple(prev_events[-self.max_events_per_track :]),
                    )
                    continue

                if eff_roi["status"] != "empty_free":
                    # Honest: only emit mid_flight_drop when effector ROI is positively observed_free!
                    continue

                # Build other active entities' footprints so an unrelated tabletop twin is never mistaken for a dropped item
                other_active_boxes: list[tuple[np.ndarray, np.ndarray]] = []
                for o_eid, o_mem in self._memory.items():
                    if o_eid == eid:
                        continue
                    o_lc = prev_lifecycles.get(o_eid)
                    o_st_name = str(getattr(o_lc, "state", "")) if o_lc is not None else ""
                    if o_st_name in ("held_by_effector", "missing_after_revisit"):
                        continue
                    other_active_boxes.append(
                        (
                            np.asarray(o_mem.last_centroid_xyz_m, dtype=np.float64),
                            np.asarray(o_mem.extents_xyz_m, dtype=np.float64),
                        )
                    )

                def _overlaps_other_active(c_xyz: Sequence[float]) -> bool:
                    cx, cy = float(c_xyz[0]), float(c_xyz[1])
                    for oc, oe in other_active_boxes:
                        if abs(cx - float(oc[0])) <= max(0.04, 0.5 * float(oe[0]) + 0.025) and abs(cy - float(oc[1])) <= max(0.04, 0.5 * float(oe[1]) + 0.025):
                            return True
                    return False

                # Check if dropped object re-appeared on support plane below while effector ROI is observed_free!
                best_drop: dict[str, Any] | None = None
                best_drop_score = -1.0
                if fast_mode:
                    # Fast-mode <2 ms budget: probe strictly the vertical column below effector instead of full workspace scan
                    drop_probe_c = np.array(
                        [
                            float(eff_pos[0]),
                            float(eff_pos[1]),
                            float(support_plane_z_m) + 0.5 * float(mem.extents_xyz_m[2]),
                        ],
                        dtype=np.float64,
                    )
                    drop_roi = _extract_roi_cluster(
                        views,
                        drop_probe_c,
                        max(0.14, float(roi_radius_m or 0.18)),
                        support_plane_z_m,
                        robot_link_capsules_world=norm_rcaps,
                        min_stride=max(1, int(stride)),
                        ref_mean_lab=mem.mean_lab,
                        ref_lab_hist=mem.lab_hist,
                        ref_extents_xyz_m=mem.extents_xyz_m,
                    )
                    if drop_roi["status"] == "cluster" and not _overlaps_other_active(drop_roi["centroid_xyz_m"]):
                        if float(np.linalg.norm(np.asarray(drop_roi["centroid_xyz_m"]) - eff_pos)) >= 0.055:
                            ls = _lab_similarity(mem.mean_lab, mem.lab_hist, drop_roi["mean_lab"], drop_roi["lab_hist"])
                            # An under-sized cluster is only excusable when the robot's own
                            # capsules demonstrably cover part of the expected footprint.
                            masked = expected_footprint_robot_masked_fraction(
                                drop_roi["centroid_xyz_m"], mem.extents_xyz_m, norm_rcaps
                            )
                            gs = obb_geometry_similarity(
                                mem.extents_xyz_m, drop_roi["extents_xyz_m"], undersize_allowance=masked
                            )
                            if ls >= self.min_reentry_lab_similarity and gs >= self.min_reentry_geometry_similarity:
                                best_drop = {
                                    **drop_roi,
                                    "camera_id": drop_roi["vis_cams"][0] if drop_roi["vis_cams"] else None,
                                    "lab_sim": ls,
                                    "geom_sim": gs,
                                    "footprint_robot_masked_fraction": masked,
                                }
                else:
                    for cand in _get_ws_clusters():
                        if float(np.linalg.norm(np.asarray(cand["centroid_xyz_m"]) - eff_pos)) < 0.055:
                            continue
                        if _overlaps_other_active(cand["centroid_xyz_m"]):
                            continue
                        c_mlab, c_lhist = _ensure_cluster_lab(cand)
                        ls = _lab_similarity(mem.mean_lab, mem.lab_hist, c_mlab, c_lhist)
                        if ls < self.min_reentry_lab_similarity:
                            continue
                        # Same evidence rule as the fast-mode branch: under-size is only
                        # excusable when robot capsules demonstrably cover the expected footprint.
                        masked = expected_footprint_robot_masked_fraction(
                            cand["centroid_xyz_m"], mem.extents_xyz_m, norm_rcaps
                        )
                        gs = obb_geometry_similarity(
                            mem.extents_xyz_m, cand["extents_xyz_m"], undersize_allowance=masked
                        )
                        cand_use = cand
                        if gs < self.min_reentry_geometry_similarity:
                            # The workspace scan subsamples large ROIs (`auto_stride` grows
                            # with ROI area), so its extent estimate can be badly
                            # under-estimated for a small object. Rejecting an identity on
                            # such a noisy estimate is not evidence-based: re-extract the
                            # candidate at full resolution and judge that instead. This can
                            # only replace a noisy estimate with a precise one -- the
                            # re-extracted cluster must still pass BOTH gates.
                            refined = _extract_roi_cluster(
                                views,
                                np.asarray(cand["centroid_xyz_m"], dtype=np.float64),
                                max(0.06, 0.75 * float(np.max(np.asarray(mem.extents_xyz_m, dtype=np.float64)))),
                                support_plane_z_m,
                                robot_link_capsules_world=norm_rcaps,
                                min_stride=1,
                                ref_mean_lab=mem.mean_lab,
                                ref_lab_hist=mem.lab_hist,
                                ref_extents_xyz_m=mem.extents_xyz_m,
                            )
                            if refined["status"] != "cluster":
                                continue
                            r_ls = _lab_similarity(
                                mem.mean_lab, mem.lab_hist, refined["mean_lab"], refined["lab_hist"]
                            )
                            if r_ls < self.min_reentry_lab_similarity:
                                continue
                            r_masked = expected_footprint_robot_masked_fraction(
                                refined["centroid_xyz_m"], mem.extents_xyz_m, norm_rcaps
                            )
                            r_gs = obb_geometry_similarity(
                                mem.extents_xyz_m, refined["extents_xyz_m"], undersize_allowance=r_masked
                            )
                            if r_gs < self.min_reentry_geometry_similarity:
                                continue
                            cand_use = refined
                            cand_use["camera_id"] = (
                                refined["vis_cams"][0] if refined.get("vis_cams") else None
                            )
                            ls, gs, masked = r_ls, r_gs, r_masked
                        sc = 0.5 * (ls + gs)
                        if sc > best_drop_score:
                            best_drop_score = sc
                            best_drop = {
                                **cand_use,
                                "lab_sim": ls,
                                "geom_sim": gs,
                                "footprint_robot_masked_fraction": masked,
                            }

                if eff_roi["status"] == "empty_free":
                    drop_loc = best_drop["centroid_xyz_m"] if best_drop is not None else tuple(float(v) for v in eff_pos)
                    disp_drop = float(np.linalg.norm(np.asarray(drop_loc) - eff_pos)) if best_drop is not None else None
                    ev_drop = DynamicEvent4D(
                        event_id=self._next_event_id(eid, "mid_flight_drop"),
                        entity_id=eid,
                        kind="mid_flight_drop",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=disp_drop,
                        speed_mps=(disp_drop / dt_s) if disp_drop is not None else None,
                        location_xyz_m=drop_loc,
                        reason="entity_dropped_from_effector_and_reacquired" if best_drop is not None else "effector_roi_observed_free_mid_flight",
                        metrics={
                            "effector_free_ratio": round(float(eff_roi["free_ratio"]), 4),
                            "reacquired_on_surface": best_drop is not None,
                            **({"lab_similarity": round(best_drop["lab_sim"], 4), "geometry_similarity": round(best_drop["geom_sim"], 4)} if best_drop else {}),
                        },
                    )
                    ent_events.append(ev_drop)
                    step_events.append(ev_drop)
                    prev_events.append(ev_drop)
                    if best_drop is not None:
                        c_drop = best_drop["centroid_xyz_m"]
                        mem.last_centroid_xyz_m = c_drop
                        mem.release_anchor_xyz_m = c_drop
                        mem.consecutive_still_steps = 0
                        lifecycle_updates[eid] = {
                            "state": "post_release_settling",
                            "world_xyz_m": c_drop,
                            "fov_status": "in_fov",
                            "observing_camera_id": best_drop["camera_id"],
                            "effector_id": None,
                            "reason": "mid_flight_drop_reacquired_on_surface",
                        }
                        if prev_st is not None:
                            updated_states_3d[eid] = self._shift_state_3d(prev_st, c_drop, best_drop["extents_xyz_m"], best_drop["z_bounds"], next_cursor)
                        prev_samples.append(
                            TrackSample4D(
                                revision=int(next_cursor.revision),
                                observation_ns=observation_ns,
                                sensor_clock_id=sensor_clock_id,
                                centroid_xyz_m=c_drop,
                                velocity_xyz_mps=None,
                                obb_extents_xyz_m=best_drop["extents_xyz_m"],
                                lifecycle_state="post_release_settling",
                                observing_camera_id=best_drop["camera_id"],
                            )
                        )
                        updated_tracks[eid] = EntityTrack4D(
                            entity_id=eid,
                            samples=tuple(prev_samples[-self.max_samples_per_track :]),
                            current_velocity_xyz_mps=None,
                            is_settling=True,
                            recent_events=tuple(prev_events[-self.max_events_per_track :]),
                        )
                    else:
                        if eid in updated_states_3d:
                            updated_states_3d[eid] = self._degrade_state_visibility(
                                updated_states_3d[eid],
                                "unknown",
                                "mid_flight_drop_location_unobserved",
                            )
                        lifecycle_updates[eid] = {
                            "state": "unknown",
                            "world_xyz_m": None,
                            "fov_status": "unknown",
                            "observing_camera_id": None,
                            "effector_id": None,
                            "reason": "mid_flight_drop_location_unobserved",
                        }
                        updated_tracks[eid] = EntityTrack4D(
                            entity_id=eid,
                            samples=tuple(prev_samples[-self.max_samples_per_track :]),
                            current_velocity_xyz_mps=None,
                            is_settling=False,
                            recent_events=tuple(prev_events[-self.max_events_per_track :]),
                        )
                continue

            # --- BRANCH B: Free / Settling / Occluded entity tracking ---
            # When Pillar 1 already produced a freshly verified, unambiguous, mask-isolated 3D cluster
            # for `eid` on this exact cursor, evaluate Lab/OBB similarity directly against that cluster
            # so unmasked 2D-XY connected components never fuse enclosing alcoves/dispensers onto it
            # (while still enforcing the strict Lab >= 0.60 & OBB >= 0.60 occlusion re-entry red line!).
            roi: dict[str, Any] | None = None
            fresh_st = fresh_entity_states_3d.get(eid) if fresh_entity_states_3d else None
            if (
                fresh_st is not None
                and getattr(fresh_st, "visibility", None) == "verified"
                and getattr(fresh_st, "last_verified_cursor", None) == next_cursor
                and not bool(getattr(fresh_st, "is_residual", False))
                and not bool((getattr(fresh_st, "metrics", None) or {}).get("label_ambiguity", False))
                and not (getattr(fresh_st, "metrics", None) or {}).get("superseded_by_entity_id")
                and any(
                    str(pr).startswith("mask:") or str(pr) == "external_mask_2d"
                    for pr in (getattr(fresh_st, "provenance_sources", None) or ())
                )
            ):
                f_cams = [str(c) for c in (getattr(fresh_st, "observing_camera_ids", ()) or ()) if str(c) in views_by_id]
                if f_cams:
                    f_fixed = [c for c in f_cams if c not in mobile_cam_ids]
                    f_mob_int: list[str] = []
                    f_mob_brd: list[str] = []
                    proj_boxes = getattr(fresh_st, "projected_bboxes_by_cam", None) or {}
                    for cid_f in f_cams:
                        if cid_f not in mobile_cam_ids:
                            continue
                        vw_f = views_by_id[cid_f]
                        bx_f = proj_boxes.get(cid_f)
                        if bx_f is not None and len(bx_f) == 4:
                            mx = float(self.mobile_border_margin_frac) * float(vw_f.width)
                            my = float(self.mobile_border_margin_frac) * float(vw_f.height)
                            cx_px = 0.5 * (float(bx_f[0]) + float(bx_f[2]))
                            cy_px = 0.5 * (float(bx_f[1]) + float(bx_f[3]))
                            if cx_px < mx or cx_px > (float(vw_f.width) - mx) or cy_px < my or cy_px > (float(vw_f.height) - my):
                                f_mob_brd.append(cid_f)
                            else:
                                f_mob_int.append(cid_f)
                        else:
                            f_mob_int.append(cid_f)
                    roi = {
                        "status": "cluster",
                        "vis_cams": tuple(f_cams),
                        "fixed_vis_cams": tuple(f_fixed),
                        "mobile_interior_vis_cams": tuple(f_mob_int),
                        "mobile_border_vis_cams": tuple(f_mob_brd),
                        "mobile_border_only": bool(not f_fixed and not f_mob_int and f_mob_brd),
                        "occ_cams": (),
                        "oof_cams": (),
                        "free_ratio": 0.0,
                        "centroid_xyz_m": tuple(float(v) for v in fresh_st.obb.center_xyz_m),
                        "extents_xyz_m": tuple(float(v) for v in fresh_st.obb.extents_xyz_m),
                        "z_bounds": (float(fresh_st.height.z_min_m), float(fresh_st.height.z_max_m)),
                        "mean_lab": tuple(float(v) for v in fresh_st.mean_lab),
                        "lab_hist": tuple(float(v) for v in fresh_st.lab_hist),
                        "point_count": int((fresh_st.metrics or {}).get("point_count", max(1, int(fresh_st.voxel_count)))),
                    }
            if roi is None:
                search_r = max(0.085, 1.8 * float(max(mem.extents_xyz_m[:2])))
                if roi_radius_m is not None:
                    search_r = max(0.06, float(roi_radius_m))
                eff_min_h = min(0.010, max(0.003, 0.40 * float(mem.extents_xyz_m[2])))
                roi = _extract_roi_cluster(
                    views,
                    prev_c_arr,
                    search_r,
                    mem.support_plane_z_m,
                    min_height_above_support_m=eff_min_h,
                    robot_link_capsules_world=norm_rcaps,
                    min_stride=max(1, int(stride)) if fast_mode else 1,
                    ref_mean_lab=mem.mean_lab,
                    ref_lab_hist=mem.lab_hist,
                    ref_extents_xyz_m=mem.extents_xyz_m,
                    mobile_camera_ids=mobile_cam_ids,
                    border_margin_frac=self.mobile_border_margin_frac,
                )

            # Handle occlusion or out-of-FOV honestly (preserve prior verified signature & location!)
            if roi["status"] in ("occluded", "out_of_fov"):
                mem.was_occluded_or_oof = True
                mem.mobile_disp_streak = 0
                mem.pending_mobile_centroid_xyz_m = None
                mem.mobile_reentry_streak = 0
                new_st = "remembered_out_of_fov" if roi["status"] == "out_of_fov" else "unknown"
                new_fov = "out_of_fov" if roi["status"] == "out_of_fov" else "occluded"
                if eid in updated_states_3d:
                    updated_states_3d[eid] = self._degrade_state_visibility(
                        updated_states_3d[eid],
                        "out_of_fov" if roi["status"] == "out_of_fov" else "occluded",
                        f"entity_{new_fov}_during_track_step",
                    )
                lifecycle_updates[eid] = {
                    "state": new_st,
                    "world_xyz_m": mem.last_centroid_xyz_m,
                    "fov_status": new_fov,
                    "observing_camera_id": None,
                    "effector_id": None,
                    "reason": f"entity_{new_fov}_during_track_step",
                    "newly_verified": False,
                }
                continue

            # If local ROI is empty, scan workspace in case entity rolled/slipped farther than search_r
            matched_cluster: dict[str, Any] | None = None
            lab_sim = 0.0
            geom_sim = 0.0
            rejected_foreign = False

            prev_was_occ = (
                (prev_st is not None and getattr(prev_st, "visibility", None) in ("occluded", "out_of_fov"))
                or (prev_lc is not None and getattr(prev_lc, "fov_status", None) in ("occluded", "out_of_fov"))
            )
            if prev_was_occ:
                mem.was_occluded_or_oof = True
            is_creation_frame = (
                len(prev_samples) == 0
                and mem.observed_ticks == 0
                and not mem.was_occluded_or_oof
                and not prev_was_occ
                and (prev_lc is None or prev_lc_state == "unknown")
            )
            if roi["status"] == "cluster":
                lab_sim = _lab_similarity(mem.mean_lab, mem.lab_hist, roi["mean_lab"], roi["lab_hist"])
                geom_sim = obb_geometry_similarity(mem.extents_xyz_m, roi["extents_xyz_m"])
                # Never apply occlusion-reentry foreign-object rejection to an entity on its own creation frame!
                if is_creation_frame and (lab_sim >= 0.50 or not any(mem.lab_hist)):
                    matched_cluster = {
                        **roi,
                        "camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                    }
                else:
                    # During occlusion re-entry (HARD RED LINE): strictly enforce BOTH Lab >= 0.60 AND OBB >= 0.60!
                    need_strict = mem.was_occluded_or_oof or prev_lc_state in ("unknown", "remembered_out_of_fov")
                    lab_thr = self.min_reentry_lab_similarity if need_strict else 0.50
                    geom_thr = self.min_reentry_geometry_similarity if need_strict else 0.50
                    if lab_sim >= lab_thr and geom_sim >= geom_thr:
                        matched_cluster = {
                            **roi,
                            "camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                        }
                    else:
                        rejected_foreign = True

            if matched_cluster is None and (not fast_mode) and (roi["status"] != "cluster" or not rejected_foreign):
                # Workspace fallback search (catches long post-release rolls!)
                best_sc = -1.0
                for cand in _get_ws_clusters():
                    if cand.get("mobile_border_only"):
                        continue
                    c_mlab, c_lhist = _ensure_cluster_lab(cand)
                    ls = _lab_similarity(mem.mean_lab, mem.lab_hist, c_mlab, c_lhist)
                    gs = obb_geometry_similarity(mem.extents_xyz_m, cand["extents_xyz_m"])
                    if ls >= self.min_reentry_lab_similarity and gs >= self.min_reentry_geometry_similarity:
                        dist_c = float(np.linalg.norm(np.asarray(cand["centroid_xyz_m"]) - prev_c_arr))
                        sc = 0.5 * (ls + gs) - 0.20 * dist_c
                        if sc > best_sc:
                            best_sc = sc
                            matched_cluster = cand
                            lab_sim, geom_sim = ls, gs

            if matched_cluster is None:
                # Moving-wrist frustum-border slivers must neither reject nor retire an entity on their own!
                if roi.get("mobile_border_only"):
                    mem.mobile_disp_streak = 0
                    mem.pending_mobile_centroid_xyz_m = None
                    mem.mobile_reentry_streak = 0
                    continue
                # Either foreign object rejected on re-entry OR entity missing after revisit!
                if rejected_foreign:
                    if eid in updated_states_3d:
                        updated_states_3d[eid] = self._degrade_state_visibility(
                            updated_states_3d[eid],
                            "unknown",
                            "occlusion_reentry_rejected_foreign_object",
                        )
                    lifecycle_updates[eid] = {
                        "state": "unknown",
                        "world_xyz_m": mem.last_centroid_xyz_m,
                        "fov_status": "in_fov",
                        "observing_camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                        "effector_id": None,
                        "reason": "occlusion_reentry_rejected_foreign_object",
                        "newly_verified": False,
                        "metrics": {
                            "lab_similarity": round(lab_sim, 4),
                            "geometry_similarity": round(geom_sim, 4),
                            "min_lab_similarity": self.min_reentry_lab_similarity,
                            "min_geometry_similarity": self.min_reentry_geometry_similarity,
                        },
                    }
                elif roi["status"] == "empty_free":
                    updated_states_3d.pop(eid, None)
                    self._memory.pop(eid, None)
                    lifecycle_updates[eid] = {
                        "state": "missing_after_revisit",
                        "world_xyz_m": mem.last_centroid_xyz_m,
                        "fov_status": "in_fov",
                        "observing_camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                        "effector_id": None,
                        "reason": "entity_absent_observed_free_in_track_step",
                        "newly_verified": False,
                    }
                continue

            # Moving-wrist frustum-border guard:
            # Clusters seen ONLY near a moving wrist image border are frustum-clipped and must NOT emit
            # spurious `occlusion_reentry` / `planar_displacement` / `external_perturbation` or poison centroids.
            corroborated_by_fixed = bool(matched_cluster.get("fixed_vis_cams"))
            mobile_border_only = bool(matched_cluster.get("mobile_border_only", False))
            if mobile_border_only:
                mem.mobile_disp_streak = 0
                mem.pending_mobile_centroid_xyz_m = None
                mem.mobile_reentry_streak = 0
                continue

            # Matched valid entity cluster! Compute 4D kinematics & state transitions
            c_now = matched_cluster["centroid_xyz_m"]
            c_now_arr = np.asarray(c_now, dtype=np.float64)
            disp_prev = float(np.linalg.norm(c_now_arr - prev_c_arr))
            if is_creation_frame or (prev_sample is None and not is_settling and disp_prev <= 0.010):
                vel_arr = np.zeros(3, dtype=np.float64)
            else:
                vel_arr = (c_now_arr - prev_c_arr) / dt_s
            speed_mps = float(np.linalg.norm(vel_arr))
            vel_t = (float(vel_arr[0]), float(vel_arr[1]), float(vel_arr[2]))
            cam_used = matched_cluster.get("camera_id")

            # Check occlusion re-entry event first (mobile-only interior requires >= 2 persistent ticks)
            was_occ = (not is_creation_frame) and (
                mem.was_occluded_or_oof or prev_lc_state in ("unknown", "remembered_out_of_fov")
            )
            reentry_confirmed = False
            if was_occ:
                if corroborated_by_fixed:
                    reentry_confirmed = True
                else:
                    mem.mobile_reentry_streak += 1
                    if mem.mobile_reentry_streak >= self.mobile_event_persistence_frames:
                        reentry_confirmed = True
                if reentry_confirmed:
                    mem.was_occluded_or_oof = False
                    mem.mobile_reentry_streak = 0
                    ev_re = DynamicEvent4D(
                        event_id=self._next_event_id(eid, "occlusion_reentry"),
                        entity_id=eid,
                        kind="occlusion_reentry",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=disp_prev,
                        speed_mps=speed_mps,
                        location_xyz_m=c_now,
                        reason="entity_reidentified_after_occlusion_with_lab_and_obb_match",
                        metrics={
                            "lab_similarity": round(lab_sim, 4),
                            "geometry_similarity": round(geom_sim, 4),
                            "corroborated_by_fixed": corroborated_by_fixed,
                        },
                    )
                    ent_events.append(ev_re)
                    step_events.append(ev_re)
                    prev_events.append(ev_re)
                else:
                    # Wait for >= 2 persistent interior-FOV wrist ticks before emitting occlusion_reentry
                    continue
            else:
                mem.mobile_reentry_streak = 0

            # Check post-release settling vs motion
            new_lc_state = "in_fov_verified"
            new_reason = "tracked_4d_verified"
            defer_mobile_commit = False
            if is_settling:
                anchor = np.asarray(mem.release_anchor_xyz_m or mem.last_centroid_xyz_m, dtype=np.float64)
                disp_anchor = float(np.linalg.norm(c_now_arr - anchor))
                if disp_prev > self.post_release_disp_threshold_m or speed_mps > self.post_release_speed_threshold_mps:
                    mem.consecutive_still_steps = 0
                    new_lc_state = "post_release_settling"
                    new_reason = "post_release_motion_detected"
                    ev_m = DynamicEvent4D(
                        event_id=self._next_event_id(eid, "post_release_motion"),
                        entity_id=eid,
                        kind="post_release_motion",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=disp_anchor,
                        speed_mps=speed_mps,
                        location_xyz_m=c_now,
                        reason="post_release_roll_or_slip_exceeded_threshold",
                        metrics={"step_displacement_m": round(disp_prev, 5), "anchor_displacement_m": round(disp_anchor, 5)},
                    )
                    ent_events.append(ev_m)
                    step_events.append(ev_m)
                    prev_events.append(ev_m)
                elif speed_mps < self.settle_speed_threshold_mps:
                    mem.consecutive_still_steps += 1
                    if mem.consecutive_still_steps >= self.settle_consecutive_frames:
                        is_settling = False
                        mem.release_anchor_xyz_m = None
                        new_lc_state = "relocated_verified"
                        new_reason = "post_release_settled_verified"
                        ev_s = DynamicEvent4D(
                            event_id=self._next_event_id(eid, "post_release_settled"),
                            entity_id=eid,
                            kind="post_release_settled",
                            cursor=next_cursor,
                            observation_ns=observation_ns,
                            displacement_m=disp_anchor,
                            speed_mps=speed_mps,
                            location_xyz_m=c_now,
                            reason="post_release_velocity_settled_for_consecutive_frames",
                            metrics={"consecutive_still_steps": mem.consecutive_still_steps},
                        )
                        ent_events.append(ev_s)
                        step_events.append(ev_s)
                        prev_events.append(ev_s)
                    else:
                        new_lc_state = "post_release_settling"
                        new_reason = "post_release_settling_awaiting_confirmation"
                else:
                    mem.consecutive_still_steps = 0
                    new_lc_state = "post_release_settling"
                    new_reason = "post_release_settling_in_progress"
            else:
                planar_disp = float(math.hypot(c_now_arr[0] - prev_c_arr[0], c_now_arr[1] - prev_c_arr[1]))
                vert_disp = float(abs(c_now_arr[2] - prev_c_arr[2]))
                wants_planar = (not was_occ) and (not is_creation_frame) and planar_disp >= 0.015 and vert_disp <= 0.025
                wants_perturb = (not was_occ) and (not is_creation_frame) and (not wants_planar) and (
                    disp_prev > 0.018 or (prev_sample is not None and disp_prev >= 0.008 and speed_mps > 0.045)
                )
                if wants_planar or wants_perturb:
                    disp_confirmed = corroborated_by_fixed
                    if not disp_confirmed:
                        if (
                            mem.pending_mobile_centroid_xyz_m is not None
                            and float(
                                np.linalg.norm(
                                    c_now_arr - np.asarray(mem.pending_mobile_centroid_xyz_m, dtype=np.float64)
                                )
                            )
                            <= 0.030
                        ):
                            mem.mobile_disp_streak += 1
                        else:
                            mem.mobile_disp_streak = 1
                        mem.pending_mobile_centroid_xyz_m = c_now
                        if mem.mobile_disp_streak >= self.mobile_event_persistence_frames:
                            disp_confirmed = True
                            mem.mobile_disp_streak = 0
                            mem.pending_mobile_centroid_xyz_m = None
                        else:
                            defer_mobile_commit = True
                    else:
                        mem.mobile_disp_streak = 0
                        mem.pending_mobile_centroid_xyz_m = None

                    if disp_confirmed and wants_planar:
                        new_lc_state = "relocated_verified"
                        new_reason = "planar_displacement_detected"
                        ev_pl = DynamicEvent4D(
                            event_id=self._next_event_id(eid, "planar_displacement"),
                            entity_id=eid,
                            kind="planar_displacement",
                            cursor=next_cursor,
                            observation_ns=observation_ns,
                            displacement_m=planar_disp,
                            speed_mps=speed_mps,
                            location_xyz_m=c_now,
                            reason="entity_displaced_laterally_on_support_plane",
                            metrics={
                                "planar_displacement_m": round(planar_disp, 5),
                                "vertical_delta_m": round(vert_disp, 5),
                                "corroborated_by_fixed": corroborated_by_fixed,
                            },
                        )
                        ent_events.append(ev_pl)
                        step_events.append(ev_pl)
                        prev_events.append(ev_pl)
                    elif disp_confirmed and wants_perturb:
                        new_lc_state = "relocated_verified"
                        new_reason = "external_perturbation_detected"
                        ev_p = DynamicEvent4D(
                            event_id=self._next_event_id(eid, "external_perturbation"),
                            entity_id=eid,
                            kind="external_perturbation",
                            cursor=next_cursor,
                            observation_ns=observation_ns,
                            displacement_m=disp_prev,
                            speed_mps=speed_mps,
                            location_xyz_m=c_now,
                            reason="unexpected_entity_displacement_detected",
                            metrics={"corroborated_by_fixed": corroborated_by_fixed},
                        )
                        ent_events.append(ev_p)
                        step_events.append(ev_p)
                        prev_events.append(ev_p)
                else:
                    mem.mobile_disp_streak = 0
                    mem.pending_mobile_centroid_xyz_m = None
                    if was_occ:
                        new_lc_state = "relocated_verified" if disp_prev > 0.025 else "in_fov_verified"
                        new_reason = "occlusion_reentry_verified"

            if defer_mobile_commit:
                # Hold off committing mobile-only unconfirmed displacement until >= 2 persistent interior ticks
                continue

            mem.last_centroid_xyz_m = c_now
            mem.observed_ticks += 1
            lifecycle_updates[eid] = {
                "state": new_lc_state,
                "world_xyz_m": c_now,
                "fov_status": "in_fov",
                "observing_camera_id": cam_used,
                "effector_id": None,
                "reason": new_reason,
                "newly_verified": True,
                "metrics": {"lab_similarity": round(lab_sim, 4), "geometry_similarity": round(geom_sim, 4)},
            }
            if prev_st is not None:
                updated_states_3d[eid] = self._shift_state_3d(
                    prev_st,
                    c_now,
                    matched_cluster["extents_xyz_m"],
                    matched_cluster["z_bounds"],
                    next_cursor,
                )

            sample = TrackSample4D(
                revision=int(next_cursor.revision),
                observation_ns=observation_ns,
                sensor_clock_id=sensor_clock_id,
                centroid_xyz_m=c_now,
                velocity_xyz_mps=vel_t,
                obb_extents_xyz_m=matched_cluster["extents_xyz_m"],
                lifecycle_state=new_lc_state,
                observing_camera_id=cam_used,
            )
            prev_samples.append(sample)
            updated_tracks[eid] = EntityTrack4D(
                entity_id=eid,
                samples=tuple(prev_samples[-self.max_samples_per_track :]),
                current_velocity_xyz_mps=vel_t,
                is_settling=is_settling,
                recent_events=tuple(prev_events[-self.max_events_per_track :]),
            )

        # --- Intruder detection (fast stride-4 foreground scan outside known entities) ---
        intruder_list: list[dict[str, Any]] = []
        next_pending_mobile_intruders: list[tuple[np.ndarray, int]] = []
        all_eff_xyz: tuple[np.ndarray, ...] = (*eff_xyz_by_owner.values(), *eff_xyz_flat.values())
        if detect_intruders:
            known_boxes = []
            for eid, m_ent in self._memory.items():
                lc_u = lifecycle_updates.get(eid)
                lc_p = prev_lifecycles.get(eid)
                eff_st = str(lc_u["state"]) if lc_u is not None else (str(getattr(lc_p, "state", "")) if lc_p is not None else "")
                if eff_st in ("missing_after_revisit", "held_by_effector"):
                    continue
                known_boxes.append(
                    (
                        eid,
                        np.asarray(m_ent.last_centroid_xyz_m, dtype=np.float64),
                        np.asarray(m_ent.extents_xyz_m, dtype=np.float64),
                    )
                )
            for cand in _get_ws_clusters():
                c_pos = np.asarray(cand["centroid_xyz_m"], dtype=np.float64)
                c_ext = cand["extents_xyz_m"]
                # Ignore room-scale static background structures (>0.35m)
                if max(c_ext) > 0.35:
                    continue
                # Moving-wrist frustum-border guard: suppress border-only wrist slivers completely,
                # and require >= 2 persistent interior-FOV ticks for wrist-only (uncorroborated) intruders.
                if cand.get("mobile_border_only"):
                    continue
                # Ignore clusters overlapping any known entity's padded XY footprint or active effector
                overlaps_known = False
                for _, kc, ke in known_boxes:
                    hx = max(0.08, 0.5 * float(ke[0]) + 0.055)
                    hy = max(0.08, 0.5 * float(ke[1]) + 0.055)
                    if abs(float(c_pos[0] - kc[0])) <= hx and abs(float(c_pos[1] - kc[1])) <= hy:
                        overlaps_known = True
                        break
                if overlaps_known:
                    continue
                overlaps_static_bg = False
                for bc, be in self._static_bg_boxes:
                    hx = max(0.06, 0.5 * float(be[0]) + 0.04)
                    hy = max(0.06, 0.5 * float(be[1]) + 0.04)
                    hz = max(0.06, 0.5 * float(be[2]) + 0.04)
                    if (
                        abs(float(c_pos[0] - bc[0])) <= hx
                        and abs(float(c_pos[1] - bc[1])) <= hy
                        and abs(float(c_pos[2] - bc[2])) <= hz
                    ):
                        overlaps_static_bg = True
                        break
                if overlaps_static_bg:
                    continue
                if any(float(np.linalg.norm(c_pos - ep)) <= 0.08 for ep in all_eff_xyz):
                    continue
                if norm_rcaps and bool(mask_points_in_world_capsules(c_pos.reshape(1, 3), norm_rcaps, pad_m=0.025)[0]):
                    continue
                corrob_fixed = bool(cand.get("fixed_vis_cams"))
                if not corrob_fixed:
                    prev_streak = 0
                    for p_pos, p_st in self._pending_mobile_intruders:
                        if float(np.linalg.norm(c_pos - p_pos)) <= 0.10:
                            prev_streak = max(prev_streak, int(p_st))
                    cur_streak = prev_streak + 1
                    next_pending_mobile_intruders.append((c_pos.copy(), cur_streak))
                    if cur_streak < self.mobile_event_persistence_frames:
                        continue
                # Novel dynamic foreground object (e.g., human hand/arm entering workspace)
                approaching = [
                    eid
                    for eid, kc, ke in known_boxes
                    if max(float(ke[0]), float(ke[1]), float(ke[2])) <= 0.35
                    and float(np.linalg.norm(c_pos - kc)) <= 0.16
                ]
                intruder_list.append(
                    {
                        "centroid_xyz_m": [round(float(v), 5) for v in cand["centroid_xyz_m"]],
                        "extents_xyz_m": [round(float(v), 5) for v in cand["extents_xyz_m"]],
                        "point_count": int(cand["point_count"]),
                        "camera_id": cand["camera_id"],
                        "corroborated_by_fixed": corrob_fixed,
                        "approaching_entity_ids": approaching,
                    }
                )
                for near_eid in approaching:
                    ev_int = DynamicEvent4D(
                        event_id=self._next_event_id(near_eid, "intruder_interference"),
                        entity_id=near_eid,
                        kind="intruder_interference",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=None,
                        speed_mps=None,
                        location_xyz_m=cand["centroid_xyz_m"],
                        reason="untracked_dynamic_intruder_near_entity",
                        metrics={"corroborated_by_fixed": corrob_fixed},
                    )
                    step_events.append(ev_int)
                    if near_eid in updated_tracks:
                        tr_old = updated_tracks[near_eid]
                        updated_tracks[near_eid] = EntityTrack4D(
                            entity_id=tr_old.entity_id,
                            samples=tr_old.samples,
                            current_velocity_xyz_mps=tr_old.current_velocity_xyz_mps,
                            is_settling=tr_old.is_settling,
                            recent_events=tuple((*tr_old.recent_events, ev_int)[-self.max_events_per_track :]),
                        )
        self._pending_mobile_intruders = next_pending_mobile_intruders
        for view in views:
            self._prev_cam_poses[view.camera_id] = np.asarray(view.world_from_camera_4x4, dtype=np.float64).copy()

        intruder_verdict = IntruderAlert4D(
            detected=bool(intruder_list),
            intruders=tuple(intruder_list),
            reason="dynamic_intruder_detected" if intruder_list else "no_intruder_detected",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tracks": updated_tracks,
            "states_3d": updated_states_3d,
            "lifecycle_updates": lifecycle_updates,
            "events": tuple(step_events),
            "intruder_verdict": intruder_verdict,
            "latency_ms": elapsed_ms,
        }

    @staticmethod
    def _shift_state_3d(
        prev_st: ObjectState3D,
        new_centroid: tuple[float, float, float],
        new_extents: tuple[float, float, float],
        z_bounds: tuple[float, float],
        cursor: Any,
    ) -> ObjectState3D:
        new_obb = OrientedBox3D(
            center_xyz_m=new_centroid,
            extents_xyz_m=new_extents,
            rotation_3x3=prev_st.obb.rotation_3x3,
            principal_axis_xyz=prev_st.obb.principal_axis_xyz,
            up_alignment_cos=prev_st.obb.up_alignment_cos,
        )
        z_lo, z_hi = float(z_bounds[0]), float(z_bounds[1])
        z_mid = 0.5 * (z_lo + z_hi)
        sup_z = prev_st.height.support_plane_z_m
        new_h = HeightDistribution3D(
            z_min_m=z_lo,
            z_p10_m=z_lo + 0.1 * (z_hi - z_lo),
            z_p50_m=z_mid,
            z_p90_m=z_lo + 0.9 * (z_hi - z_lo),
            z_max_m=z_hi,
            support_plane_z_m=sup_z,
            clearance_above_support_m=(z_lo - sup_z) if sup_z is not None else None,
        )
        return replace(
            prev_st,
            obb=new_obb,
            height=new_h,
            visibility="verified",
            last_verified_cursor=cursor,
        )

    @staticmethod
    def _degrade_state_visibility(
        prev_st: ObjectState3D,
        visibility: str,
        reason: str,
    ) -> ObjectState3D:
        return replace(
            prev_st,
            visibility=visibility,
            observing_camera_ids=(),
            projected_bboxes_by_cam=MappingProxyType({}),
            metrics={**dict(prev_st.metrics), "tracker_visibility_reason": reason},
        )
