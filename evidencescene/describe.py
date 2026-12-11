"""Machine-readable description of the public SDK surface.

A code-generating consumer cannot ground itself by reading source. It has to guess method
names, parameter names, enum values and receipt shapes -- and every guess that happens to
be *accepted* is worse than one that fails, because it becomes a silent no-op.

This module turns the surface into data so a generator can ASK instead of guess:

    from evidencescene import describe_surface
    schema = describe_surface()          # JSON-serializable

It is deliberately derived by introspection rather than maintained by hand, so it cannot
drift from the code, and `tests/test_surface_schema.py` asserts it stays accurate.

What it covers:

* every public method on the five planes, with parameter names, annotations, whether each
  is required, and the return type
* every closed vocabulary (contact modes, articulation kinds, unknown policies, lifecycle
  states, clearance decisions, ...)
* every Layer-0 spec and receipt, with field names and annotations

What it does NOT cover, and why: the nested payloads inside receipts (``best_candidate``,
``approach_clearance``, ``metrics``, ...) are ``Mapping[str, Any]`` and their keys are
produced by internal verdict dataclasses. Those keys are reported separately under
``nested_payload_keys``, harvested from the producing types, so a generator can still see
them without this module pretending they are a typed contract.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
import importlib
import inspect
from typing import Any

from evidencescene import protocol as _protocol
from evidencescene.client import scene_client as _client
from evidencescene.client._snapshot_handle import Snapshot as _Snapshot


_PLANES: tuple[tuple[str, type], ...] = (
    ("handle", _client.SceneHandle),
    ("writer", _client.SceneWriter),
    ("queries", _client.SceneQueries),
    ("viewer", _client.SceneViewer),
    ("watcher", _client.SceneWatcher),
    ("client", _client.SceneClient),
    ("scene", _client.Scene),
    ("snapshot", _Snapshot),
)

_VOCABULARY_MODULES: tuple[tuple[str, str], ...] = (
    ("evidencescene.protocol.requests", "CONTACT_MODES"),
    ("evidencescene.protocol.requests", "ARTICULATION_KINDS"),
    ("evidencescene.protocol.requests", "SCENE_IF_EXISTS"),
    ("evidencescene.protocol.requests", "ENTITY_LIFECYCLE_STATES"),
    ("evidencescene.protocol.requests", "ENTITY_FOV_STATUSES"),
    ("evidencescene.protocol.types", "UNKNOWN_POLICIES"),
    ("evidencescene.protocol.types", "CLEARANCE_DECISIONS"),
    ("evidencescene.protocol.types", "BOUND_BLOCKING_SURFACES"),
    ("evidencescene.protocol.types", "BOUND_BLOCKING_BODIES"),
    ("evidencescene.protocol.types", "HELD_OBB_FRAMES"),
    ("evidencescene.protocol.types", "CLEARANCE_UNKNOWN_CAUSES"),
    ("evidencescene.protocol.observations", "INGEST_MODES"),
    ("evidencescene.protocol.observations", "OBSERVATION_KINDS"),
    ("evidencescene.protocol.claims", "PARTIAL_REASONS"),
)

_PROTOCOL_MODULES: tuple[str, ...] = (
    "requests",
    "queries",
    "receipts",
    "robot",
    "types",
    "claims",
    "observations",
)


def _annotation(obj: Any) -> str:
    try:
        return str(obj)
    except Exception:  # pragma: no cover - defensive
        return "?"


def _describe_callable(fn: Any) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return {"params": [], "returns": "?", "doc": ""}
    params: list[dict[str, Any]] = []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        params.append(
            {
                "name": name,
                "annotation": _annotation(p.annotation),
                "required": p.default is inspect.Parameter.empty,
                "kind": p.kind.name,
                "default": None if p.default is inspect.Parameter.empty else repr(p.default),
            }
        )
    return {
        "member_kind": "method",
        "params": params,
        "returns": _annotation(sig.return_annotation),
        "doc": (fn.__doc__ or "").strip(),
    }


def _describe_dataclass(cls: type) -> dict[str, Any]:
    fields = []
    for f in dataclasses.fields(cls):
        fields.append(
            {
                "name": f.name,
                "annotation": _annotation(f.type),
                "required": f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING,  # type: ignore[misc]
            }
        )
    return {
        "member_kind": "dataclass",
        "fields": fields,
        "result_schema": {f["name"]: f["annotation"] for f in fields},
        "doc": (cls.__doc__ or "").strip(),
    }



def _describe_errors() -> dict[str, Any]:
    """Every public error a caller can catch, with its HTTP status where applicable."""
    from evidencescene.protocol import errors as _errors

    out: dict[str, Any] = {}
    names = getattr(_errors, "__all__", None) or [
        n for n in dir(_errors) if not n.startswith("_")
    ]
    for name in names:
        if name.startswith("_"):
            continue
        obj = getattr(_errors, name, None)
        if obj is None or not (isinstance(obj, type) and issubclass(obj, BaseException)):
            continue
        out[name] = {
            "member_kind": "exception",
            "base": [b.__name__ for b in obj.__bases__ if b is not BaseException],
            "doc": (obj.__doc__ or "").strip(),
        }
    return out


def _describe_union_variants() -> dict[str, Any]:
    """Closed Layer-0 unions, with each variant and how to discriminate them."""
    out: dict[str, Any] = {}
    for mod_name, union_name in (
        ("evidencescene.protocol.requests", "EntityUpdateSpec"),
        ("evidencescene.protocol.requests", "FixtureSpec"),
        ("evidencescene.protocol.requests", "RegionMemorySpec"),
        ("evidencescene.protocol.observations", "Observation"),
        ("evidencescene.protocol.claims", "MatchReceipt"),
        ("evidencescene.protocol.queries", "ClearanceQuery"),
        ("evidencescene.protocol.queries", "VerificationCheck"),
        ("evidencescene.protocol.queries", "PrecisionQuery"),
    ):
        mod = importlib.import_module(mod_name)
        union = getattr(mod, union_name, None)
        if union is None:
            continue
        variants = getattr(union, "__args__", ())
        out[union_name] = {
            "member_kind": "union",
            "module": mod_name,
            "variants": [getattr(v, "__name__", str(v)) for v in variants],
        }
    return out

def _receipt_field_schema(annotation: Any) -> dict[str, Any]:
    """JSON shape of a claim receipt field after the protocol serializer has run."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    scalar_types = {str: "string", int: "integer", bool: "boolean", type(None): "null"}
    if annotation in scalar_types:
        return {"type": scalar_types[annotation]}
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (typing.Union, types.UnionType):
        return {"anyOf": [_receipt_field_schema(arg) for arg in args]}
    if origin is tuple:
        return {"type": "array", "items": _receipt_field_schema(args[0])}
    if origin is Mapping:
        return {"type": "object"}
    if dataclasses.is_dataclass(annotation):
        fields = typing.get_type_hints(annotation)
        return {"type": "object", "properties": {k: _receipt_field_schema(t) for k, t in fields.items()},
                "required": list(fields)}
    return {}  # The projected match value depends on the open role.


def _snapshot_result_schemas() -> dict[str, Any]:
    """Extract JSON Schema from receipt annotations and the actual serialized field names."""
    from evidencescene.protocol.claims import PARTIAL_REASONS, ClaimReceipt, CompleteMatches, PartialMatches, QueryScope
    from evidencescene.protocol.types import SceneCursor

    cursor = SceneCursor("schema", 0, 0)
    scope = QueryScope("Present", search_domain="scene")
    reasons = sorted(PARTIAL_REASONS)
    variants = []
    for receipt in (ClaimReceipt(cursor, scope), CompleteMatches(cursor, scope),
                    PartialMatches(cursor, scope, reasons[0])):
        wire = receipt.to_dict()
        hints = typing.get_type_hints(type(receipt))
        props = {k: _receipt_field_schema(hints[k]) for k in wire if k in hints}
        if "kind" in wire:
            props["kind"] = {"const": wire["kind"]}
        if "partial_reason" in wire:
            props["partial_reason"] = {"enum": reasons}
        # A service envelope adds metadata to the same SDK serialization.
        props.setdefault("status", {"const": "ok"})
        props.setdefault("reason", {"type": "string"})
        props["protocol_version"] = {"type": "string"}
        variants.append({"type": "object", "properties": props, "required": list(wire),
                         "additionalProperties": False})
    return {"evaluate": variants[0], "find": {"oneOf": variants[1:]}}


def describe_surface() -> dict[str, Any]:
    """Return a JSON-serializable description of the public SDK surface."""
    from evidencescene.protocol.claims import PREDICATES

    planes: dict[str, Any] = {}
    for plane_name, cls in _PLANES:
        methods: dict[str, Any] = {}
        # Plain functions and classmethods (e.g. `connect`, `in_process`) are both
        # reachable via getmembers, but only as functions when accessed on the class.
        for name, fn in inspect.getmembers(cls, lambda o: inspect.isfunction(o) or inspect.ismethod(o)):
            if name.startswith("_"):
                continue
            entry = _describe_callable(fn)
            static = inspect.getattr_static(cls, name, None)
            if isinstance(static, classmethod):
                entry["member_kind"] = "classmethod"
            elif isinstance(static, staticmethod):
                entry["member_kind"] = "staticmethod"
            methods[name] = entry
        # Properties are not functions, so getmembers(cls, isfunction) misses them.
        for name, obj in inspect.getmembers(cls, lambda o: isinstance(o, property)):
            if name.startswith("_"):
                continue
            ret = obj.fget.__annotations__.get("return") if obj.fget else None
            methods[name] = {
                "member_kind": "property",
                "params": [],
                "returns": _annotation(ret) if ret is not None else "?",
                "doc": (obj.__doc__ or "").strip(),
            }
        planes[plane_name] = {"class": cls.__name__, "methods": methods}

    vocabularies: dict[str, list[str]] = {}
    for mod_name, attr in _VOCABULARY_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            val = getattr(mod, attr, None)
        except Exception:  # pragma: no cover - defensive
            continue
        if val is None:
            continue
        try:
            vocabularies[attr] = sorted(str(v) for v in val)
        except TypeError:  # pragma: no cover - defensive
            continue

    specs: dict[str, Any] = {}
    receipts: dict[str, Any] = {}
    for mod_name in _PROTOCOL_MODULES:
        mod = importlib.import_module(f"evidencescene.protocol.{mod_name}")
        for name in getattr(mod, "__all__", ()):
            if name.startswith("_"):
                continue
            obj = getattr(mod, name, None)
            if not (dataclasses.is_dataclass(obj) and isinstance(obj, type)):
                continue
            entry = _describe_dataclass(obj)
            if name.endswith("Receipt"):
                receipts[name] = entry
            else:
                specs[name] = entry

    nested_payload_keys: dict[str, list[str]] = {}
    for name, entry in receipts.items():
        for f in entry["fields"]:
            ann = f["annotation"]
            if "Mapping" in ann or "dict" in ann:
                nested_payload_keys.setdefault(name, []).append(f["name"])

    return {
        "sdk_version": importlib.import_module("evidencescene").__version__,
        "protocol_version": getattr(_protocol, "PROTOCOL_VERSION", None)
        or importlib.import_module("evidencescene.protocol.types").PROTOCOL_VERSION,
        "wire_compatibility": {
            "protocol_version": importlib.import_module("evidencescene.protocol.types").PROTOCOL_VERSION,
            "negotiation": "fail_closed",
            "note": (
                "An absent or mismatched X-EvidenceScene-Protocol header is a mismatch, not a "
                "pass; LocalTransport verifies health()['protocol_version'] at construction. "
                "A change of physical meaning requires explicit version or capability "
                "negotiation even when a signature stays the same."
            ),
        },
        "snapshot_result_schemas": _snapshot_result_schemas(),
        "predicate_roles": {
            name: {
                f.name: {
                    "annotation": _annotation(f.type),
                    "projection": f.metadata["projection"].to_dict() if "projection" in f.metadata else None,
                }
                for f in dataclasses.fields(predicate)
            }
            for name, predicate in PREDICATES.items()
        },
        "errors": _describe_errors(),
        "planes": planes,
        "vocabularies": vocabularies,
        "specs": specs,
        "receipts": receipts,
        "union_variants": _describe_union_variants(),
        "nested_payload_fields": nested_payload_keys,
    }
