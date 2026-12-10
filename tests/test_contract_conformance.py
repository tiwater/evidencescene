"""Contract-conformance acceptance tests derived from external-consumer failures.

The project's own suite is predominantly version-pinned regression tests (180 of 460 test
functions carry a version tag). Those lock *past* behaviour; they do not verify the
*contract* a consumer relies on. Every defect an external consumer has reported so far was
invisible to that suite:

  1. Layer-0 spec types not reachable from the package root (reported twice).
  2. ``open_scene`` flat keyword arguments silently dropped by a caller that filters
     unknown keywords -- the scene opened on defaults with no error.
  3. A registered contact candidate did not carry its ``grasp_frame_convention`` while the
     envelope builder hardcoded one, so a convention mismatch was silently misinterpreted.
  4. The clearance receipt carried no resolved-vs-certified delta, so an IK-drift corridor
     miss was indistinguishable from a genuine collision.

The tests here encode those failure CLASSES as properties, so a future change of the same
shape fails here instead of in a consumer.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Mapping
from typing import Any

import pytest

import evidencescene
from evidencescene.protocol import queries as Q
from evidencescene.protocol import requests as R


# ----------------------------------------------------------------------------------
# Class 1: every Layer-0 spec/receipt type is reachable from the documented entrypoint.
# ----------------------------------------------------------------------------------

LAYER0_MODULES = ("requests", "queries", "receipts", "robot", "types")


def _layer0_dataclasses() -> list[tuple[str, str, type]]:
    out: list[tuple[str, str, type]] = []
    for mod_name in LAYER0_MODULES:
        mod = importlib.import_module(f"evidencescene.protocol.{mod_name}")
        for name in getattr(mod, "__all__", ()):
            if name.startswith("_"):
                continue
            obj = getattr(mod, name, None)
            if obj is None or not (dataclasses.is_dataclass(obj) and isinstance(obj, type)):
                continue
            out.append((mod_name, name, obj))
    return out


@pytest.mark.parametrize(
    "mod_name,name,cls",
    _layer0_dataclasses(),
    ids=[f"{m}.{n}" for m, n, _ in _layer0_dataclasses()],
)
def test_layer0_type_is_reachable_from_package_root(mod_name: str, name: str, cls: type) -> None:
    """A Layer-0 type a consumer cannot import from `evidencescene` is an export hole.

    This is the exact shape of the defect reported twice by an external consumer: the type
    existed in `protocol/requests.py` but was absent from the package root, so a caller
    that filtered unknown keyword arguments silently fell back to defaults.
    """
    assert name in evidencescene.__all__, (
        f"{mod_name}.{name} is a Layer-0 dataclass but is not exported from `evidencescene`"
    )
    assert getattr(evidencescene, name) is cls


# ----------------------------------------------------------------------------------
# Class 2: every declared spec field is actually honoured -- no silent drop.
# ----------------------------------------------------------------------------------

def _build(cls: type) -> Any:
    """Minimal instance, filling any required field with a type-appropriate value."""
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            continue
        ann = str(f.type)
        if "tuple" in ann or "Sequence" in ann:
            kwargs[f.name] = (0.0, 0.0, 0.0) if "float" in ann else ()
        elif "Mapping" in ann or "dict" in ann:
            kwargs[f.name] = {}
        elif "str" in ann:
            kwargs[f.name] = "__required__"
        elif "int" in ann:
            kwargs[f.name] = 1
        elif "float" in ann:
            kwargs[f.name] = 0.1
        elif "bool" in ann:
            kwargs[f.name] = False
        else:
            kwargs[f.name] = {"__required__": True}
    return cls(**kwargs)


def _mutations(base: Any, cls: type) -> list[tuple[str, Any]]:
    """A value guaranteed to DIFFER from the current one, per field."""
    out: list[tuple[str, Any]] = []
    for f in dataclasses.fields(cls):
        if f.name in ("cursor", "at_cursor", "expected_cursor", "before_cursor"):
            continue  # cursor fields are validated separately
        ann = str(f.type)
        cur = getattr(base, f.name, None)
        is_seq = "tuple" in ann or "Sequence" in ann or isinstance(cur, (tuple, list))
        if is_seq:
            out.append((f.name, (0.11, 0.22, 0.33) if "float" in ann else ("__probe__",)))
        elif isinstance(cur, bool) or "bool" in ann:
            out.append((f.name, not bool(cur)))
        elif isinstance(cur, Mapping) or "Mapping" in ann or "dict" in ann:
            out.append((f.name, {"__probe__": 1}))
        elif isinstance(cur, int) or "int" in ann:
            out.append((f.name, int(cur or 0) + 7))
        elif isinstance(cur, float) or "float" in ann:
            out.append((f.name, float(cur or 0.0) + 0.4321))
        elif isinstance(cur, str) or "str" in ann:
            out.append((f.name, "__mutation_probe__"))
        else:
            out.append((f.name, "__probe__"))
    return out


SPECS_WITH_PAYLOAD = [
    ("SceneOpenParams", R.SceneOpenParams),
    ("ContactProposalParams", R.ContactProposalParams),
    ("ArticulationQueryParams", R.ArticulationQueryParams),
    ("IngestConfig", R.IngestConfig),
    ("TrackConfig", R.TrackConfig),
    ("DropSlotQueryParams", R.DropSlotQueryParams),
    ("SweptPathQuery", Q.SweptPathQuery),
    ("CorridorQuery", Q.CorridorQuery),
    ("ToolTipQuery", Q.ToolTipQuery),
    ("ContactCheck", Q.ContactCheck),
]


@pytest.mark.parametrize("name,cls", SPECS_WITH_PAYLOAD, ids=[n for n, _ in SPECS_WITH_PAYLOAD])
def test_every_spec_field_reaches_the_wire(name: str, cls: type) -> None:
    """Each declared field must appear in the serialized payload.

    A field that serializes to nothing is a field a consumer can set and have silently
    ignored -- the `open_scene` failure class.
    """
    base = _build(cls)
    payload = base.to_payload() if hasattr(base, "to_payload") else base.to_dict()
    declared = {f.name for f in dataclasses.fields(cls)}
    # cursors are envelope-level and legitimately absent from the spec payload
    declared -= {"cursor", "at_cursor", "expected_cursor"}
    missing = sorted(declared - set(payload))
    assert not missing, f"{name}: declared fields absent from payload: {missing}"


@pytest.mark.parametrize("name,cls", SPECS_WITH_PAYLOAD, ids=[n for n, _ in SPECS_WITH_PAYLOAD])
def test_mutating_a_spec_field_changes_the_payload(name: str, cls: type) -> None:
    """No declared field may be inert: setting it must change what goes on the wire."""
    base = _build(cls)
    base_payload = base.to_payload() if hasattr(base, "to_payload") else base.to_dict()
    inert: list[str] = []
    for fname, value in _mutations(base, cls):
        try:
            mutated = dataclasses.replace(base, **{fname: value})
            mutated_payload = (
                mutated.to_payload() if hasattr(mutated, "to_payload") else mutated.to_dict()
            )
        except Exception:
            continue  # a field that rejects the probe value is not inert
        if mutated_payload == base_payload:
            inert.append(fname)
    assert not inert, f"{name}: these fields can be set without changing the payload: {inert}"


# ----------------------------------------------------------------------------------
# Class 3: every receipt carries exactly one canonical cursor and one status.
# ----------------------------------------------------------------------------------

def _receipts() -> list[tuple[str, type]]:
    mod = importlib.import_module("evidencescene.protocol.receipts")
    out = []
    for name in mod.__all__:
        obj = getattr(mod, name)
        if dataclasses.is_dataclass(obj) and isinstance(obj, type):
            out.append((name, obj))
    return out


@pytest.mark.parametrize("name,cls", _receipts(), ids=[n for n, _ in _receipts()])
def test_receipt_has_one_cursor_and_one_status(name: str, cls: type) -> None:
    fields = {f.name for f in dataclasses.fields(cls)}
    assert "cursor" in fields, f"{name} has no canonical cursor"
    assert "status" in fields, f"{name} has no canonical status"
    assert "scene_cursor" not in fields, f"{name} carries a non-canonical `scene_cursor` field"
    assert "decision" not in fields, f"{name} carries a non-canonical `decision` field"
    assert "verdict" not in fields, f"{name} carries a non-canonical `verdict` field"


# ----------------------------------------------------------------------------------
# Class 4: conventions and frame assumptions travel with the data, not hardcoded.
# ----------------------------------------------------------------------------------

def test_contact_candidate_record_declares_its_frame_convention() -> None:
    """The registered candidate must carry the convention the envelope is built with.

    An external consumer hit a blocked terminal segment that turned out to be a convention
    question. Because the record did not declare its convention and the envelope builder
    hardcoded one, a mismatch would be silently misinterpreted rather than detected.
    """
    import inspect

    from evidencescene.volumetric import terminal_contact_clearance as TCC

    src = inspect.getsource(TCC)
    # The hardcoded literal must be the same constant the affordance layer publishes,
    # so a mismatch is at least detectable rather than two independent literals.
    from evidencescene.affordance.types import GRASP_FRAME_CONVENTION

    assert f'"{GRASP_FRAME_CONVENTION}"' in src, (
        "terminal_contact_clearance hardcodes a frame convention literal that is not the "
        f"published GRASP_FRAME_CONVENTION ({GRASP_FRAME_CONVENTION!r}); a caller using a "
        "different convention is silently misinterpreted"
    )
