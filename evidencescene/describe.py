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
import importlib
import inspect
from typing import Any

from evidencescene import protocol as _protocol
from evidencescene.client import scene_client as _client


_PLANES: tuple[tuple[str, type], ...] = (
    ("handle", _client.SceneHandle),
    ("writer", _client.SceneWriter),
    ("queries", _client.SceneQueries),
    ("viewer", _client.SceneViewer),
    ("watcher", _client.SceneWatcher),
    ("client", _client.SceneClient),
)

_VOCABULARY_MODULES: tuple[tuple[str, str], ...] = (
    ("evidencescene.protocol.requests", "CONTACT_MODES"),
    ("evidencescene.protocol.requests", "ARTICULATION_KINDS"),
    ("evidencescene.protocol.requests", "SCENE_IF_EXISTS"),
    ("evidencescene.protocol.requests", "ENTITY_LIFECYCLE_STATES"),
    ("evidencescene.protocol.requests", "ENTITY_FOV_STATUSES"),
    ("evidencescene.volumetric.clearance_primitives", "UNKNOWN_POLICIES"),
    ("evidencescene.volumetric.clearance_primitives", "CLEARANCE_DECISIONS"),
    ("evidencescene.volumetric.clearance_primitives", "HELD_OBB_FRAMES"),
    ("evidencescene.volumetric.clearance_primitives", "CLEARANCE_UNKNOWN_CAUSES"),
)

_PROTOCOL_MODULES: tuple[str, ...] = ("requests", "queries", "receipts", "robot", "types")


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
    return {"fields": fields, "doc": (cls.__doc__ or "").strip()}


def describe_surface() -> dict[str, Any]:
    """Return a JSON-serializable description of the public SDK surface."""
    planes: dict[str, Any] = {}
    for plane_name, cls in _PLANES:
        methods: dict[str, Any] = {}
        for name, fn in inspect.getmembers(cls, inspect.isfunction):
            if name.startswith("_"):
                continue
            methods[name] = _describe_callable(fn)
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
        "protocol_version": getattr(_protocol, "PROTOCOL_VERSION", None)
        or importlib.import_module("evidencescene.protocol.types").PROTOCOL_VERSION,
        "planes": planes,
        "vocabularies": vocabularies,
        "specs": specs,
        "receipts": receipts,
        "nested_payload_fields": nested_payload_keys,
    }
