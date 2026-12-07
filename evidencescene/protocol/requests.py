"""Declarative, pure-stdlib Layer-0 request parameter specs shared by SceneClient and SceneService.

Each spec provides a single source of truth for parameter defaults, normalization,
and wire-payload serialization (``to_payload`` / ``from_payload``) while keeping
100% compatibility with flat JSON wire payloads and frozen ``SceneClient`` signatures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def _opt_int(val: Any) -> int | None:
    return int(val) if val is not None else None


def _opt_str(val: Any) -> str | None:
    return str(val) if val is not None else None


def _opt_xy(val: Sequence[Any] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    return (float(val[0]), float(val[1]))


def _opt_range(val: Sequence[Any] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    if len(val) != 2:
        raise ValueError(f"preferred_reach_range_m must have length 2, got {val!r}")
    lo, hi = float(val[0]), float(val[1])
    if lo < 0.0 or hi < lo:
        raise ValueError(f"preferred_reach_range_m must satisfy 0 <= min <= max, got {(lo, hi)!r}")
    return (lo, hi)


def _opt_xyz(val: Sequence[Any] | None) -> tuple[float, float, float] | None:
    if val is None:
        return None
    return (float(val[0]), float(val[1]), float(val[2]))


def _opt_uv(val: Sequence[Any] | None) -> tuple[int, int] | None:
    if val is None:
        return None
    return (int(val[0]), int(val[1]))


@dataclass(frozen=True)
class ReachCapabilitySpec:
    """Robot wrist/finger reach envelope parameters shared by ``grasp_geometry`` & ``entity_affordances``."""

    base_xy_m: tuple[float, float] | None = None
    r_vertical_max_m: float | None = None
    preferred_reach_range_m: tuple[float, float] | None = None
    max_approach_tilt_rad: float = 0.0
    open_jaw_span_m: float | None = None
    finger_pad_length_m: float = 0.045
    wrist_to_tcp_m: float = 0.125

    def to_payload(self) -> dict[str, Any]:
        return {
            "base_xy_m": [float(self.base_xy_m[0]), float(self.base_xy_m[1])] if self.base_xy_m is not None else None,
            "r_vertical_max_m": float(self.r_vertical_max_m) if self.r_vertical_max_m is not None else None,
            "preferred_reach_range_m": (
                [float(self.preferred_reach_range_m[0]), float(self.preferred_reach_range_m[1])]
                if self.preferred_reach_range_m is not None
                else None
            ),
            "max_approach_tilt_rad": float(self.max_approach_tilt_rad),
            "open_jaw_span_m": float(self.open_jaw_span_m) if self.open_jaw_span_m is not None else None,
            "finger_pad_length_m": float(self.finger_pad_length_m),
            "wrist_to_tcp_m": float(self.wrist_to_tcp_m),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReachCapabilitySpec:
        return cls(
            base_xy_m=_opt_xy(payload.get("base_xy_m")),
            r_vertical_max_m=_opt_float(payload.get("r_vertical_max_m")),
            preferred_reach_range_m=_opt_range(payload.get("preferred_reach_range_m")),
            max_approach_tilt_rad=float(payload.get("max_approach_tilt_rad", 0.0)),
            open_jaw_span_m=_opt_float(payload.get("open_jaw_span_m")),
            finger_pad_length_m=float(payload.get("finger_pad_length_m", 0.045)),
            wrist_to_tcp_m=float(payload.get("wrist_to_tcp_m", 0.125)),
        )


@dataclass(frozen=True)
class DropSlotQueryParams:
    """Declarative request contract for ``propose_drop_slots``."""

    region_id: str
    item_footprint_xy_m: tuple[float, float] | None = None
    item_entity_id: str | None = None
    item_yaw_rad: float | None = None
    max_slots: int = 4
    min_wall_margin_m: float = 0.015
    min_clearance_m: float = 0.020
    allow_stable_stacking: bool = False
    max_stack_height_m: float | None = None
    packing_mode: str = "balanced"
    allow_tight_fallback: bool = False
    use_merged_region_memory: bool = True
    reachable_xy_bounds_m: tuple[float, float, float, float] | None = None
    reachable_circles_xy_m: tuple[dict[str, Any], ...] | None = None

    @staticmethod
    def normalize_circles(circles: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]] | None:
        if circles is None:
            return None
        out: list[dict[str, Any]] = []
        for c in circles:
            cd = dict(c)
            if "center_xy_m" in cd and cd["center_xy_m"] is not None:
                cxy = cd["center_xy_m"]
                cd["center_xy_m"] = [float(cxy[0]), float(cxy[1])]
            if "max_radius_m" in cd and cd["max_radius_m"] is not None:
                cd["max_radius_m"] = float(cd["max_radius_m"])
            if "min_radius_m" in cd and cd["min_radius_m"] is not None:
                cd["min_radius_m"] = float(cd["min_radius_m"])
            out.append(cd)
        return out

    def to_payload(self) -> dict[str, Any]:
        return {
            "region_id": str(self.region_id),
            "item_footprint_xy_m": list(self.item_footprint_xy_m) if self.item_footprint_xy_m is not None else None,
            "item_entity_id": self.item_entity_id,
            "item_yaw_rad": float(self.item_yaw_rad) if self.item_yaw_rad is not None else None,
            "max_slots": int(self.max_slots),
            "min_wall_margin_m": float(self.min_wall_margin_m),
            "min_clearance_m": float(self.min_clearance_m),
            "allow_stable_stacking": bool(self.allow_stable_stacking),
            "max_stack_height_m": float(self.max_stack_height_m) if self.max_stack_height_m is not None else None,
            "packing_mode": str(self.packing_mode),
            "allow_tight_fallback": bool(self.allow_tight_fallback),
            "use_merged_region_memory": bool(self.use_merged_region_memory),
            "reachable_xy_bounds_m": [float(v) for v in self.reachable_xy_bounds_m] if self.reachable_xy_bounds_m is not None else None,
            "reachable_circles_xy_m": self.normalize_circles(self.reachable_circles_xy_m),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> DropSlotQueryParams:
        raw_bounds = payload.get("reachable_xy_bounds_m")
        bounds = (
            (float(raw_bounds[0]), float(raw_bounds[1]), float(raw_bounds[2]), float(raw_bounds[3]))
            if raw_bounds is not None
            else None
        )
        raw_circles = cls.normalize_circles(payload.get("reachable_circles_xy_m"))
        pack_mode = str(payload.get("packing_mode", "balanced") or "balanced").strip().lower()
        if pack_mode not in ("balanced", "tight", "auto"):
            raise ValueError(f"Unsupported packing_mode {pack_mode!r}; expected 'balanced', 'tight', or 'auto'")
        allow_tight = bool(payload.get("allow_tight_fallback", False)) or (pack_mode == "auto")
        return cls(
            region_id=str(payload["region_id"]),
            item_footprint_xy_m=_opt_xy(payload.get("item_footprint_xy_m")),
            item_entity_id=payload.get("item_entity_id"),
            item_yaw_rad=_opt_float(payload.get("item_yaw_rad")),
            max_slots=int(payload.get("max_slots", 4)),
            min_wall_margin_m=float(payload.get("min_wall_margin_m", 0.015)),
            min_clearance_m=float(payload.get("min_clearance_m", 0.020)),
            allow_stable_stacking=bool(payload.get("allow_stable_stacking", False)),
            max_stack_height_m=_opt_float(payload.get("max_stack_height_m")),
            packing_mode=pack_mode,
            allow_tight_fallback=allow_tight,
            use_merged_region_memory=bool(payload.get("use_merged_region_memory", True)),
            reachable_xy_bounds_m=bounds,
            reachable_circles_xy_m=tuple(raw_circles) if raw_circles is not None else None,
        )


@dataclass(frozen=True)
class ReceptacleStabilityParams:
    """Declarative request contract for ``verify_receptacle_stability``."""

    region_id: str | None = None
    entity_id: str | None = None
    camera_id: str | None = None
    displacement_threshold_m: float = 0.020
    min_visible_envelope_fraction: float = 0.65
    min_extent_consistency_ratio: float = 0.72

    def to_payload(self) -> dict[str, Any]:
        return {
            "region_id": _opt_str(self.region_id),
            "entity_id": _opt_str(self.entity_id),
            "camera_id": _opt_str(self.camera_id),
            "displacement_threshold_m": float(self.displacement_threshold_m),
            "min_visible_envelope_fraction": float(self.min_visible_envelope_fraction),
            "min_extent_consistency_ratio": float(self.min_extent_consistency_ratio),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReceptacleStabilityParams:
        return cls(
            region_id=_opt_str(payload.get("region_id")),
            entity_id=_opt_str(payload.get("entity_id")),
            camera_id=_opt_str(payload.get("camera_id")),
            displacement_threshold_m=float(payload.get("displacement_threshold_m", 0.020)),
            min_visible_envelope_fraction=float(payload.get("min_visible_envelope_fraction", 0.65)),
            min_extent_consistency_ratio=float(payload.get("min_extent_consistency_ratio", 0.72)),
        )


@dataclass(frozen=True)
class RegionMergeParams:
    """Declarative request contract for ``merge_region_observation``."""

    region_id: str
    replace: bool = False
    max_age_revisions: int | None = None
    update_entity_graph: bool = True
    update_clearance_field: bool = True
    unmerge_crowded_clusters: bool = True
    plane_z_m: float | None = None
    dedup_radius_m: float = 0.045
    clock_id: str | None = None
    observation_ns: int | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "region_id": str(self.region_id),
            "replace": bool(self.replace),
            "max_age_revisions": _opt_int(self.max_age_revisions),
            "update_entity_graph": bool(self.update_entity_graph),
            "update_clearance_field": bool(self.update_clearance_field),
            "unmerge_crowded_clusters": bool(self.unmerge_crowded_clusters),
            "plane_z_m": _opt_float(self.plane_z_m),
            "dedup_radius_m": float(self.dedup_radius_m),
            "clock_id": self.clock_id,
            "observation_ns": _opt_int(self.observation_ns),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RegionMergeParams:
        return cls(
            region_id=str(payload["region_id"]),
            replace=bool(payload.get("replace", False)),
            max_age_revisions=_opt_int(payload.get("max_age_revisions")),
            update_entity_graph=bool(payload.get("update_entity_graph", True)),
            update_clearance_field=bool(payload.get("update_clearance_field", True)),
            unmerge_crowded_clusters=bool(payload.get("unmerge_crowded_clusters", True)),
            plane_z_m=_opt_float(payload.get("plane_z_m")),
            dedup_radius_m=float(payload.get("dedup_radius_m", 0.045)),
            clock_id=payload.get("clock_id"),
            observation_ns=_opt_int(payload.get("observation_ns")),
        )


@dataclass(frozen=True)
class ReanchorRevoluteParams:
    """Declarative request contract for ``reanchor_revolute_fixture``."""

    fixture_id: str
    hinge_xyz_m: tuple[float, float, float] | None = None
    camera_id: str | None = None
    panel_pixel_uv: tuple[int, int] | None = None
    panel_xyz_m: tuple[float, float, float] | None = None
    closed_panel_normal_xyz: tuple[float, float, float] | None = None
    hinge_axis: str | None = None
    baseline_state: str | None = None
    preserve_baseline_state: bool = True

    def to_payload(self) -> dict[str, Any]:
        return {
            "fixture_id": str(self.fixture_id),
            "hinge_xyz_m": list(self.hinge_xyz_m) if self.hinge_xyz_m is not None else None,
            "camera_id": self.camera_id,
            "panel_pixel_uv": list(self.panel_pixel_uv) if self.panel_pixel_uv is not None else None,
            "panel_xyz_m": list(self.panel_xyz_m) if self.panel_xyz_m is not None else None,
            "closed_panel_normal_xyz": list(self.closed_panel_normal_xyz) if self.closed_panel_normal_xyz is not None else None,
            "hinge_axis": self.hinge_axis,
            "baseline_state": self.baseline_state,
            "preserve_baseline_state": bool(self.preserve_baseline_state),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReanchorRevoluteParams:
        return cls(
            fixture_id=str(payload["fixture_id"]),
            hinge_xyz_m=_opt_xyz(payload.get("hinge_xyz_m")),
            camera_id=payload.get("camera_id"),
            panel_pixel_uv=_opt_uv(payload.get("panel_pixel_uv")),
            panel_xyz_m=_opt_xyz(payload.get("panel_xyz_m")),
            closed_panel_normal_xyz=_opt_xyz(payload.get("closed_panel_normal_xyz")),
            hinge_axis=payload.get("hinge_axis"),
            baseline_state=payload.get("baseline_state"),
            preserve_baseline_state=bool(payload.get("preserve_baseline_state", True)),
        )


@dataclass(frozen=True)
class PixelQueryItem:
    """Single calibrated 2D pixel backprojection query item."""

    camera_id: str
    u: float
    v: float
    patch_radius_px: int = 2

    def to_payload(self) -> dict[str, Any]:
        return {
            "camera_id": str(self.camera_id),
            "u": float(self.u),
            "v": float(self.v),
            "patch_radius_px": int(self.patch_radius_px),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PixelQueryItem:
        return cls(
            camera_id=str(payload["camera_id"]),
            u=float(payload["u"]),
            v=float(payload["v"]),
            patch_radius_px=int(payload.get("patch_radius_px", 2)),
        )


__all__ = [
    "DropSlotQueryParams",
    "PixelQueryItem",
    "ReachCapabilitySpec",
    "ReanchorRevoluteParams",
    "ReceptacleStabilityParams",
    "RegionMergeParams",
]
