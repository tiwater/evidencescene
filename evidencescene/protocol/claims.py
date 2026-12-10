"""Layer-0 claim, pattern and receipt types for the semantic read interface.

`Snapshot.evaluate(claim) -> ClaimReceipt` answers a closed proposition.
`Snapshot.find(pattern) -> MatchReceipt[T]` answers a predicate with exactly one typed
open role and reports whether the enumeration is complete in the requested domain.

These are pure data with runtime argument-role validation. Nothing here reaches the scene:
the types exist so a caller can construct a well-formed question and a generator can
discover the legal shapes, before any evaluation is implemented.

Role validation is the point of this module. A predicate constructor must reject an
argument of the wrong role rather than accept it and fail later: an entity reference, an
effector reference and a display name are different things, and a display name that happens
to look like an entity id must not silently become one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from dataclasses import fields
from typing import Any, Generic, Literal, Mapping, TypeVar

from evidencescene.protocol.types import SceneCursor


# Closed verdict vocabulary. A bare `str` status lets `status != "refuted"` treat
# `unknown` as a pass, which is the most common mistake a generated script makes. The
# annotation is a Literal and the receipt exposes named predicates, so neither a type
# checker nor a runtime branch can silently accept an unknown verdict.
ClaimStatus = Literal["supported", "refuted", "unknown"]
CLAIM_STATUSES: frozenset[str] = frozenset({"supported", "refuted", "unknown"})


# Closed vocabulary for PartialMatches.partial_reason. A reason is always one of these, so
# a caller can branch on it; "unspecified" is not an acceptable answer because "additional
# members may exist" must always say why.
PARTIAL_REASONS: frozenset[str] = frozenset(
    {
        "domain_not_fully_observed",
        "candidate_may_be_occluded",
        "attribution_unresolved",
        "registered_records_only",
        "evidence_stale",
    }
)


# ----------------------------------------------------------------------------------
# References
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityRef:
    """An instance within one scene and epoch.

    Equality includes all three fields, so a reference from another scene or a previous
    epoch never compares equal to a current one.
    """

    scene_id: str
    epoch: int
    entity_id: str

    def __post_init__(self) -> None:
        if not str(self.scene_id).strip():
            raise ValueError("EntityRef.scene_id must be non-empty")
        if not str(self.entity_id).strip():
            raise ValueError("EntityRef.entity_id must be non-empty")
        object.__setattr__(self, "scene_id", str(self.scene_id))
        object.__setattr__(self, "entity_id", str(self.entity_id))
        object.__setattr__(self, "epoch", int(self.epoch))

    def to_dict(self) -> dict[str, Any]:
        return {"scene_id": self.scene_id, "epoch": self.epoch, "entity_id": self.entity_id}


@dataclass(frozen=True)
class EffectorRef:
    """A robot effector. Distinct from an entity reference and from a display name."""

    robot_id: str
    effector_id: str

    def __post_init__(self) -> None:
        if not str(self.robot_id).strip():
            raise ValueError("EffectorRef.robot_id must be non-empty")
        if not str(self.effector_id).strip():
            raise ValueError("EffectorRef.effector_id must be non-empty")
        object.__setattr__(self, "robot_id", str(self.robot_id))
        object.__setattr__(self, "effector_id", str(self.effector_id))

    def to_dict(self) -> dict[str, Any]:
        return {"robot_id": self.robot_id, "effector_id": self.effector_id}


# ----------------------------------------------------------------------------------
# Typed projection markers (open roles)
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Projection:
    """A typed open role. One per supported projection, so a pattern names its own type."""

    name: str
    value_type: str

    def __repr__(self) -> str:  # pragma: no cover - display only
        return self.name

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value_type": self.value_type}


@dataclass(frozen=True)
class RegionRef:
    """A named region within one scene and epoch. Distinct from an entity instance."""

    scene_id: str
    epoch: int
    region_id: str

    def __post_init__(self) -> None:
        if not str(self.scene_id).strip():
            raise ValueError("RegionRef.scene_id must be non-empty")
        if not str(self.region_id).strip():
            raise ValueError("RegionRef.region_id must be non-empty")
        object.__setattr__(self, "scene_id", str(self.scene_id))
        object.__setattr__(self, "region_id", str(self.region_id))
        object.__setattr__(self, "epoch", int(self.epoch))

    def to_dict(self) -> dict[str, Any]:
        return {"scene_id": self.scene_id, "epoch": self.epoch, "region_id": self.region_id}


ENTITY = Projection("ENTITY", "EntityRef")
CATEGORY = Projection("CATEGORY", "str")
NAME = Projection("NAME", "str")
REGION = Projection("REGION", "RegionRef")

PROJECTIONS: Mapping[str, Projection] = MappingProxyType(
    {p.name: p for p in (ENTITY, CATEGORY, NAME, REGION)}
)


# ----------------------------------------------------------------------------------
# Role validation
# ----------------------------------------------------------------------------------


def _require_entity_ref(value: Any, field_name: str, *, allow_projection: Projection | None) -> Any:
    if isinstance(value, Projection):
        if allow_projection is not None and value == allow_projection:
            return value
        raise ValueError(
            f"{field_name} accepts an EntityRef"
            + (f" or the {allow_projection.name} projection" if allow_projection else "")
            + f", not the {value.name} projection"
        )
    if isinstance(value, EntityRef):
        return value
    raise ValueError(
        f"{field_name} must be an EntityRef"
        + (f" or the {allow_projection.name} projection" if allow_projection else "")
        + f", got {type(value).__name__}. A display name or entity id string is not an "
        "EntityRef; construct one explicitly so scene and epoch are carried."
    )


def _require_effector_ref(value: Any, field_name: str) -> EffectorRef:
    if isinstance(value, EffectorRef):
        return value
    raise ValueError(
        f"{field_name} must be an EffectorRef, got {type(value).__name__}. "
        "An entity reference or a name is not an effector reference."
    )


def _require_str(value: Any, field_name: str, *, allow_projection: Projection | None) -> Any:
    if isinstance(value, Projection):
        if allow_projection is not None and value == allow_projection:
            return value
        raise ValueError(
            f"{field_name} accepts a str"
            + (f" or the {allow_projection.name} projection" if allow_projection else "")
            + f", not the {value.name} projection"
        )
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"{field_name} must be a non-empty str, got {type(value).__name__}")


def _require_cursor(value: Any, field_name: str) -> SceneCursor:
    if isinstance(value, SceneCursor):
        return value
    raise ValueError(f"{field_name} must be a SceneCursor, got {type(value).__name__}")


# ----------------------------------------------------------------------------------
# Predicates
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Holds:
    """`effector` holds `entity`. The entity role may be open (`ENTITY`)."""

    effector: EffectorRef
    entity: EntityRef | Projection = field(metadata={"projection": ENTITY})

    def __post_init__(self) -> None:
        object.__setattr__(self, "effector", _require_effector_ref(self.effector, "Holds.effector"))
        object.__setattr__(
            self, "entity", _require_entity_ref(self.entity, "Holds.entity", allow_projection=ENTITY)
        )

    @property
    def open_roles(self) -> tuple[str, ...]:
        return ("entity",) if isinstance(self.entity, Projection) else ()


@dataclass(frozen=True)
class Inside:
    """`entity` is inside `region`. The entity role may be open."""

    entity: EntityRef | Projection = field(metadata={"projection": ENTITY})
    region: RegionRef | Projection = field(metadata={"projection": REGION})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "entity", _require_entity_ref(self.entity, "Inside.entity", allow_projection=ENTITY)
        )
        if isinstance(self.region, Projection):
            if self.region != REGION:
                raise ValueError(
                    f"Inside.region accepts a RegionRef or REGION, not {self.region.name}"
                )
        elif not isinstance(self.region, RegionRef):
            raise ValueError(
                f"Inside.region must be a RegionRef or the REGION projection, got "
                f"{type(self.region).__name__}. An EntityRef is an instance, not a region."
            )

    @property
    def open_roles(self) -> tuple[str, ...]:
        roles = []
        if isinstance(self.entity, Projection):
            roles.append("entity")
        if isinstance(self.region, Projection):
            roles.append("region")
        return tuple(roles)


@dataclass(frozen=True)
class Category:
    """`entity` has estimated category `value`. Either role may be open."""

    entity: EntityRef | Projection = field(metadata={"projection": ENTITY})
    value: str | Projection = field(metadata={"projection": CATEGORY})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "entity", _require_entity_ref(self.entity, "Category.entity", allow_projection=ENTITY)
        )
        object.__setattr__(
            self, "value", _require_str(self.value, "Category.value", allow_projection=CATEGORY)
        )

    @property
    def open_roles(self) -> tuple[str, ...]:
        roles = []
        if isinstance(self.entity, Projection):
            roles.append("entity")
        if isinstance(self.value, Projection):
            roles.append("value")
        return tuple(roles)


@dataclass(frozen=True)
class AssignedName:
    """`entity` has operator-assigned name `value`. Distinct from observed text."""

    entity: EntityRef
    value: str | Projection = field(metadata={"projection": NAME})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "entity", _require_entity_ref(self.entity, "AssignedName.entity", allow_projection=None)
        )
        object.__setattr__(
            self, "value", _require_str(self.value, "AssignedName.value", allow_projection=NAME)
        )

    @property
    def open_roles(self) -> tuple[str, ...]:
        return ("value",) if isinstance(self.value, Projection) else ()


@dataclass(frozen=True)
class Present:
    """Which entities are present. The entity role is open."""

    entity: EntityRef | Projection = field(default=ENTITY, metadata={"projection": ENTITY})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "entity", _require_entity_ref(self.entity, "Present.entity", allow_projection=ENTITY)
        )

    @property
    def open_roles(self) -> tuple[str, ...]:
        return ("entity",) if isinstance(self.entity, Projection) else ()


@dataclass(frozen=True)
class Retained:
    """`effector` has held `entity` since the reference cursor. A temporal claim."""

    effector: EffectorRef
    entity: EntityRef
    since: SceneCursor

    def __post_init__(self) -> None:
        object.__setattr__(self, "effector", _require_effector_ref(self.effector, "Retained.effector"))
        object.__setattr__(
            self, "entity", _require_entity_ref(self.entity, "Retained.entity", allow_projection=None)
        )
        object.__setattr__(self, "since", _require_cursor(self.since, "Retained.since"))

    @property
    def open_roles(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True)
class Exists:
    """Binds the single open role of `pattern`, producing a closed claim."""

    pattern: Holds | Inside | Category | AssignedName | Present

    def __post_init__(self) -> None:
        if type(self.pattern) not in PREDICATES.values():
            raise ValueError(
                f"Exists requires a predicate with an open_roles property, got "
                f"{type(self.pattern).__name__}"
            )
        roles = self.pattern.open_roles
        if len(roles) != 1:
            raise ValueError(
                f"Exists binds exactly one open role, but {type(self.pattern).__name__} has "
                f"{len(roles)}: {roles}"
            )


PREDICATES: Mapping[str, type] = MappingProxyType(
    {c.__name__: c for c in (Holds, Inside, Category, AssignedName, Present, Retained)}
)



@dataclass(frozen=True)
class QueryScope:
    """What a find/evaluate answer covers.

    A receipt must state the predicate, the bound roles and the searched domain, because a
    verdict is only meaningful relative to what was asked. An empty scope would make
    "complete" unverifiable.
    """

    predicate: str
    bound_roles: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    open_role: str | None = None
    open_role_type: str | None = None
    search_domain: str = ""

    def __post_init__(self) -> None:
        if not str(self.predicate).strip():
            raise ValueError("QueryScope.predicate must be non-empty")
        if not str(self.search_domain).strip():
            raise ValueError(
                "QueryScope.search_domain must be non-empty: a verdict is only meaningful "
                "relative to the domain that was searched"
            )
        object.__setattr__(self, "bound_roles", MappingProxyType(dict(self.bound_roles)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate": self.predicate,
            "bound_roles": dict(self.bound_roles),
            "open_role": self.open_role,
            "open_role_type": self.open_role_type,
            "search_domain": self.search_domain,
        }

    def to_wire_dict(self) -> dict[str, Any]:
        """JSON-safe form, tagging typed references in ``bound_roles``."""
        return encode_wire(self.to_dict())



# ----------------------------------------------------------------------------------
# Wire encoding for reference types
# ----------------------------------------------------------------------------------
# A receipt must round-trip through JSON on the daemon transport, and a local caller must
# get the same public types as a remote one. Typed references therefore carry a tag so
# they can be decoded back into EntityRef / EffectorRef / Projection rather than arriving
# as anonymous dicts.

_REF_TAGS = {
    "EntityRef": EntityRef,
    "EffectorRef": EffectorRef,
    "RegionRef": RegionRef,
    "Projection": Projection,
}

# A claim or pattern is itself a typed value, so it needs its own tag. Without this the
# JSON transport flattens a predicate into a bare mapping and the producer can no longer
# tell which proposition it was asked about.
_CLAIM_TAGS = {c.__name__: c for c in (Holds, Inside, Category, AssignedName, Present, Retained, Exists)}


def encode_wire(value: Any) -> Any:
    """Encode a receipt payload for JSON, tagging typed references and predicates."""
    if type(value).__name__ in _CLAIM_TAGS:
        return {
            "__claim__": type(value).__name__,
            **{f.name: encode_wire(getattr(value, f.name)) for f in fields(value)},
        }
    if isinstance(value, (EntityRef, EffectorRef, RegionRef, Projection)):
        return {"__ref__": type(value).__name__, **value.to_dict()}
    if isinstance(value, Mapping):
        return {str(k): encode_wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_wire(v) for v in value]
    if isinstance(value, SceneCursor):
        return value.to_dict()
    return value


def decode_wire(value: Any) -> Any:
    """Inverse of :func:`encode_wire`, reconstructing the tagged public types."""
    if isinstance(value, Mapping):
        claim_tag = value.get("__claim__")
        if claim_tag in _CLAIM_TAGS:
            payload = {k: decode_wire(v) for k, v in value.items() if k != "__claim__"}
            return _CLAIM_TAGS[claim_tag](**payload)
        tag = value.get("__ref__")
        if tag in _REF_TAGS:
            payload = {k: v for k, v in value.items() if k != "__ref__"}
            return _REF_TAGS[tag](**payload)
        # A cursor must be reconstructed before the generic mapping walk, or it stays a dict.
        if {"scene_id", "epoch", "revision"} == set(value):
            return SceneCursor(str(value["scene_id"]), int(value["epoch"]), int(value["revision"]))
        return {str(k): decode_wire(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_wire(v) for v in value]
    return value


# ----------------------------------------------------------------------------------
# Receipts
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimReceipt:
    """Result of ``Snapshot.evaluate(claim)``.

    One status of ``supported`` / ``refuted`` / ``unknown``. The proposition is named by the
    claim the caller supplied, so a status never changes meaning with the call shape.
    """

    cursor: SceneCursor
    scope: QueryScope
    status: ClaimStatus = "unknown"
    claim: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    reason: str = ""
    evidence: tuple[Mapping[str, Any], ...] = ()
    reobservation_hint: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.scope, QueryScope):
            raise ValueError(
                f"ClaimReceipt.scope must be a QueryScope, got {type(self.scope).__name__}. "
                "An evaluate verdict is only meaningful relative to a declared search domain."
            )
        if str(self.status) not in CLAIM_STATUSES:
            raise ValueError(
                f"ClaimReceipt.status must be one of {sorted(CLAIM_STATUSES)}, got {self.status!r}"
            )
        object.__setattr__(self, "claim", MappingProxyType(dict(self.claim)))

    @property
    def is_supported(self) -> bool:
        """True only for a positively established claim. `unknown` is never supported."""
        return self.status == "supported"

    @property
    def is_refuted(self) -> bool:
        return self.status == "refuted"

    @property
    def is_unknown(self) -> bool:
        return self.status == "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": self.status,
            "claim": encode_wire(dict(self.claim)),
            "scope": encode_wire(self.scope.to_dict()),
            "reason": self.reason,
            "evidence": [encode_wire(dict(e)) for e in self.evidence],
            "reobservation_hint": (
                encode_wire(dict(self.reobservation_hint)) if self.reobservation_hint else None
            ),
        }


T = TypeVar("T")


@dataclass(frozen=True)
class CompleteMatches(Generic[T]):
    """The matches exhaust the requested domain.

    A complete search refutes membership for an in-domain value it omits.
    """

    cursor: SceneCursor
    scope: QueryScope
    matches: tuple[T, ...] = ()
    evidence: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scope, QueryScope):
            raise ValueError(
                f"CompleteMatches.scope must be a QueryScope, got {type(self.scope).__name__}. "
                "A complete verdict is only meaningful relative to a declared search domain."
            )

    complete: bool = field(default=True, init=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "complete",
            "cursor": self.cursor.to_dict(),
            "matches": [encode_wire(m) for m in self.matches],
            "scope": encode_wire(self.scope.to_dict()),
            "evidence": [encode_wire(dict(e)) for e in self.evidence],
        }


@dataclass(frozen=True)
class PartialMatches(Generic[T]):
    """Additional or unidentified members may exist.

    A partial search alone cannot establish that an omitted value is absent, so it never
    refutes membership. ``partial_reason`` is machine-readable.
    """

    cursor: SceneCursor
    scope: QueryScope
    partial_reason: str
    known_matches: tuple[T, ...] = ()
    evidence: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scope, QueryScope):
            raise ValueError(
                f"PartialMatches.scope must be a QueryScope, got {type(self.scope).__name__}"
            )
        if str(self.partial_reason) not in PARTIAL_REASONS:
            raise ValueError(
                f"PartialMatches.partial_reason must be one of {sorted(PARTIAL_REASONS)}, "
                f"got {self.partial_reason!r}. 'Additional members may exist' must always say "
                "why, so there is no unspecified default."
            )

    complete: bool = field(default=False, init=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "partial",
            "cursor": self.cursor.to_dict(),
            "known_matches": [encode_wire(m) for m in self.known_matches],
            "partial_reason": self.partial_reason,
            "scope": encode_wire(self.scope.to_dict()),
            "evidence": [encode_wire(dict(e)) for e in self.evidence],
        }


MatchReceipt = CompleteMatches | PartialMatches

#: A closed proposition accepted by ``Snapshot.evaluate``. Every role is bound.
Claim = Holds | Inside | Category | AssignedName | Present | Retained | Exists

#: A predicate with exactly one open role, accepted by ``Snapshot.find``.
Pattern = Holds | Inside | Category | AssignedName | Present


__all__ = [
    "CLAIM_STATUSES",
    "CATEGORY",
    "ClaimStatus",
    "ENTITY",
    "NAME",
    "PARTIAL_REASONS",
    "PROJECTIONS",
    "REGION",
    "AssignedName",
    "Category",
    "ClaimReceipt",
    "CompleteMatches",
    "EffectorRef",
    "EntityRef",
    "Exists",
    "Holds",
    "Inside",
    "MatchReceipt",
    "Claim",
    "Pattern",
    "PartialMatches",
    "PREDICATES",
    "Present",
    "Projection",
    "QueryScope",
    "RegionRef",
    "Retained",
    "decode_wire",
    "encode_wire",
]
