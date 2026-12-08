"""Dataset-derived object knowledge catalog, affordance specs, and physical prior consistency gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

from evidencescene.affordance.types import HollowRimGeometry3D, PriorConsistencyVerdict
from evidencescene.spatial_relations import EntityGeometry3D


def default_catalog_path() -> Path:
    """Return the path to the packaged dataset-derived 3D affordance catalog JSON."""
    return Path(__file__).resolve().parents[1] / "data" / "default_affordance_catalog.json"


@dataclass(frozen=True)
class AffordanceSpec:
    """Declarative specification for one physical interaction mode on an object archetype."""

    affordance_type: str  # "grasp_body" | "grasp_rim" | "grasp_neck" | "grasp_handle" | "place_inside" | "place_on" | "pull_open" | "push_close" | "swing_open" | ...
    target_part: str  # "body" | "rim" | "neck" | "handle" | "interior" | "top_surface" | "front_face" | "lid" | ...
    approach_mode: str = "top_down"  # "top_down" | "radial_rim" | "side_radial" | "front_normal"
    preferred_grasp_depth_m: float = 0.018
    required_parts: tuple[str, ...] = ()
    intents: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AffordanceSpec:
        return cls(
            affordance_type=str(data["affordance_type"]),
            target_part=str(data["target_part"]),
            approach_mode=str(data.get("approach_mode", "top_down")),
            preferred_grasp_depth_m=float(data.get("preferred_grasp_depth_m", 0.018)),
            required_parts=tuple(str(p) for p in data.get("required_parts", ())),
            intents=tuple(str(i).strip().lower() for i in data.get("intents", ()) if str(i).strip()),
        )


@dataclass(frozen=True)
class ObjectAffordanceSpec:
    """Extensible, JSON-serializable structural prior and affordance schema for an object class."""

    spec_id: str
    archetype: str
    aliases: tuple[str, ...] = ()
    domain: str = "general"
    height_range_m: tuple[float, float] | None = None
    minor_width_range_m: tuple[float, float] | None = None
    major_length_range_m: tuple[float, float] | None = None
    constraint_strength: str = "strict"  # "strict" | "advisory"
    is_hollow: bool = False
    has_handle: bool = False
    is_articulated: bool = False
    articulation_axis: str | None = None  # "prismatic_front_normal" | "revolute_vertical_hinge" | ...
    articulation_range: tuple[float, float] | None = None
    avoid_parts: tuple[str, ...] = ()
    affordances: tuple[AffordanceSpec, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObjectAffordanceSpec:
        def _rng(key: str, *, allow_negative: bool = False) -> tuple[float, float] | None:
            v = data.get(key)
            if v is None:
                return None
            if len(v) != 2:
                raise ValueError(f"{key} must be a 2-element [min, max] sequence")
            lo, hi = float(v[0]), float(v[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or (not allow_negative and lo < 0) or hi < lo:
                raise ValueError(f"Invalid range for {key}: {(lo, hi)}")
            return (lo, hi)

        strength = str(data.get("constraint_strength", "strict")).strip().lower()
        if strength not in ("strict", "advisory"):
            raise ValueError(f"constraint_strength must be 'strict' or 'advisory', got {strength!r}")

        return cls(
            spec_id=str(data["spec_id"]),
            archetype=str(data.get("archetype", data["spec_id"])),
            aliases=tuple(str(a).strip().lower() for a in data.get("aliases", ()) if str(a).strip()),
            domain=str(data.get("domain", "general")),
            height_range_m=_rng("height_range_m"),
            minor_width_range_m=_rng("minor_width_range_m"),
            major_length_range_m=_rng("major_length_range_m"),
            constraint_strength=strength,
            is_hollow=bool(data.get("is_hollow", False)),
            has_handle=bool(data.get("has_handle", False)),
            is_articulated=bool(data.get("is_articulated", False)),
            articulation_axis=str(data["articulation_axis"]) if data.get("articulation_axis") is not None else None,
            articulation_range=_rng("articulation_range", allow_negative=True),
            avoid_parts=tuple(str(p).strip().lower() for p in data.get("avoid_parts", ()) if str(p).strip()),
            affordances=tuple(AffordanceSpec.from_dict(a) for a in data.get("affordances", ())),
            provenance=dict(data.get("provenance") or {}),
        )


class ObjectKnowledgeRegistry:
    """Extensible registry mapping open-vocabulary labels or spec IDs to dataset-derived physical priors."""

    def __init__(
        self,
        *,
        load_builtins: bool = True,
        catalog_path: str | Path | None = None,
    ) -> None:
        self._specs: dict[str, ObjectAffordanceSpec] = {}
        self._catalog_metadata: dict[str, Any] = {}
        if catalog_path is not None:
            self.load_catalog_file(catalog_path)
        elif load_builtins:
            default_path = default_catalog_path()
            if default_path.is_file():
                self.load_catalog_file(default_path)

    @classmethod
    def from_catalog_file(cls, path: str | Path) -> ObjectKnowledgeRegistry:
        """Create a registry populated exclusively from a JSON catalog pack."""
        return cls(load_builtins=False, catalog_path=path)

    @property
    def catalog_metadata(self) -> dict[str, Any]:
        return dict(self._catalog_metadata)

    def load_catalog_file(self, path: str | Path) -> int:
        """Load and register all specs from a versioned JSON catalog pack."""
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            specs_raw = payload
        else:
            specs_raw = payload.get("specs", [])
            self._catalog_metadata = {
                k: v for k, v in payload.items() if k != "specs"
            }
        count = 0
        for item in specs_raw:
            self.register(ObjectAffordanceSpec.from_dict(item))
            count += 1
        return count

    def register(self, spec: ObjectAffordanceSpec) -> None:
        self._specs[spec.spec_id.strip().lower()] = spec

    def register_from_dict(self, payload: Mapping[str, Any]) -> ObjectAffordanceSpec:
        spec = ObjectAffordanceSpec.from_dict(payload)
        self.register(spec)
        return spec

    def list_specs(self) -> list[str]:
        return sorted(self._specs.keys())

    def get(self, spec_id: str) -> ObjectAffordanceSpec | None:
        return self._specs.get(spec_id.strip().lower())

    def resolve(self, label_or_spec_id: str | None) -> ObjectAffordanceSpec | None:
        """Resolve an exact ``spec_id`` or longest matching generic alias phrase; returns None if unknown."""
        if not label_or_spec_id:
            return None
        raw_key = label_or_spec_id.strip().lower()
        if raw_key in self._specs:
            return self._specs[raw_key]
        norm = re.sub(r"[^a-z0-9]+", " ", raw_key).strip()
        if not norm:
            return None
        if norm in self._specs:
            return self._specs[norm]
        # Prefer longest exact phrase match among aliases (e.g. "tomato sauce" before "sauce")
        best_spec: ObjectAffordanceSpec | None = None
        best_len = 0
        padded = f" {norm} "
        for spec in self._specs.values():
            for alias in spec.aliases:
                al_norm = re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()
                if al_norm and f" {al_norm} " in padded and len(al_norm) > best_len:
                    best_len = len(al_norm)
                    best_spec = spec
        return best_spec



def check_prior_consistency(
    geom: EntityGeometry3D,
    spec: ObjectAffordanceSpec | None,
    *,
    hollow_rim: HollowRimGeometry3D | None = None,
    tolerance_m: float = 0.018,
) -> PriorConsistencyVerdict:
    """Check whether measured 3D geometry is physically consistent with a claimed ObjectAffordanceSpec."""
    if spec is None:
        pose_state = "flat" if geom.height_m < 0.045 else "upright"
        return PriorConsistencyVerdict(
            status="no_prior",
            spec_id=None,
            inferred_pose_state=pose_state,
            metrics={
                "height_m": geom.height_m,
                "minor_width_m": geom.minor_width_m,
                "major_length_m": geom.major_length_m,
                "measured_height_m": geom.height_m,
                "measured_minor_width_m": geom.minor_width_m,
                "measured_major_length_m": geom.major_length_m,
            },
        )

    conflicts: list[str] = []
    pose_state = "upright"

    # Check if the object might be tipped on its side (while validating cross-sectional width so
    # oversized blocks never pass as tipped slender objects, and without rejecting tipped cylinders
    # whose diameter overlaps their upright height range).
    tipped_match = False
    if spec.height_range_m is not None and spec.minor_width_range_m is not None:
        h_lo, h_hi = spec.height_range_m
        w_lo, w_hi = spec.minor_width_range_m
        w_max_tipped = float(spec.major_length_range_m[1]) if spec.major_length_range_m is not None else w_hi
        if (
            (w_lo - tolerance_m <= geom.height_m <= w_hi + tolerance_m)
            and (h_lo - tolerance_m <= geom.major_length_m <= h_hi + tolerance_m)
            and (w_lo - tolerance_m <= geom.minor_width_m <= w_max_tipped + tolerance_m)
        ):
            tipped_match = True

    if spec.height_range_m is not None:
        h_lo, h_hi = spec.height_range_m
        if geom.height_m < h_lo - tolerance_m:
            if tipped_match:
                pose_state = "tipped"
            else:
                conflicts.append(f"height_{geom.height_m:.3f}m_below_prior_min_{h_lo:.3f}m")
        elif geom.height_m > h_hi + tolerance_m:
            conflicts.append(f"height_{geom.height_m:.3f}m_above_prior_max_{h_hi:.3f}m")

    if spec.minor_width_range_m is not None and not tipped_match:
        w_lo, w_hi = spec.minor_width_range_m
        if geom.minor_width_m < w_lo - tolerance_m:
            conflicts.append(f"minor_width_{geom.minor_width_m:.3f}m_below_prior_min_{w_lo:.3f}m")
        elif geom.minor_width_m > w_hi + tolerance_m:
            conflicts.append(f"minor_width_{geom.minor_width_m:.3f}m_above_prior_max_{w_hi:.3f}m")

    if spec.major_length_range_m is not None and not tipped_match:
        l_lo, l_hi = spec.major_length_range_m
        if geom.major_length_m < l_lo - tolerance_m:
            conflicts.append(f"major_length_{geom.major_length_m:.3f}m_below_prior_min_{l_lo:.3f}m")
        elif geom.major_length_m > l_hi + tolerance_m:
            conflicts.append(f"major_length_{geom.major_length_m:.3f}m_above_prior_max_{l_hi:.3f}m")

    if pose_state == "upright" and geom.height_m < 0.045:
        pose_state = "flat"

    if not conflicts:
        status = "consistent"
    elif spec.constraint_strength == "advisory":
        status = "advisory_mismatch"
    else:
        status = "conflict"
    return PriorConsistencyVerdict(
        status=status,
        spec_id=spec.spec_id,
        inferred_pose_state=pose_state,
        conflicts=tuple(conflicts),
        metrics={
            "measured_height_m": geom.height_m,
            "measured_minor_width_m": geom.minor_width_m,
            "measured_major_length_m": geom.major_length_m,
            "prior_height_range_m": spec.height_range_m,
            "prior_minor_width_range_m": spec.minor_width_range_m,
            "constraint_strength": spec.constraint_strength,
            "detected_hollow": hollow_rim.is_hollow if hollow_rim else False,
        },
    )

