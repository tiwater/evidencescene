"""Tests for the properties a code-generating consumer depends on.

Generated code is untrusted code. Its characteristic failures are not crashes but
*plausible mistakes that happen to be accepted*:

  1. it guesses an enum value that is not in the vocabulary
  2. it passes a keyword that no longer exists, and the caller's kwarg filter drops it
  3. it reads a receipt field or a nested payload key that does not exist
  4. it treats ``unknown`` as a positive verdict

Each of these must fail LOUDLY at the point the mistake is written. These tests assert
that property over the whole surface rather than for individual fields, so a new spec or
a new enum field inherits the guarantee automatically.
"""

from __future__ import annotations

import dataclasses
import inspect
import json

import pytest

import evidencescene
from evidencescene import describe_surface
from evidencescene.client import scene_client as _client
from evidencescene.protocol import queries as Q
from evidencescene.protocol import requests as R


# ----------------------------------------------------------------------------------
# 1. A guessed enum value must be rejected where it is written, with the legal set.
# ----------------------------------------------------------------------------------

# Values a generator plausibly invents for each field, including natural-language task
# verbs that must never be accepted as geometry.
PLAUSIBLE_GUESSES = {
    "contact_mode": ["pour", "transport_liquid", "mug_handle", "grasp", "pick", "push", "pull"],
    "if_exists": ["create", "open", "replace", "new", "overwrite"],
    "kind": ["door", "drawer", "prismatic_door", "hinged", "slider"],
    "state": ["verified", "visible", "moved", "gone", "present"],
    "fov_status": ["visible", "seen", "hidden", "blocked"],
    "unknown_policy": ["ignore", "trust_me", "permissive", "lenient"],
}

SPEC_VOCAB = {
    (R.ContactProposalParams, "contact_mode"): R.CONTACT_MODES,
    (R.SceneOpenParams, "if_exists"): R.SCENE_IF_EXISTS,
    (R.ArticulationQueryParams, "kind"): R.ARTICULATION_KINDS,
    (R.LifecycleUpdate, "state"): R.ENTITY_LIFECYCLE_STATES,
    (R.LifecycleUpdate, "fov_status"): R.ENTITY_FOV_STATUSES,
    (Q.SweptPathQuery, "unknown_policy"): None,  # validated by the query itself
}


@pytest.mark.parametrize(
    "cls,field,vocab",
    [(c, f, v) for (c, f), v in SPEC_VOCAB.items() if v is not None],
    ids=[f"{c.__name__}.{f}" for (c, f), v in SPEC_VOCAB.items() if v is not None],
)
def test_guessed_enum_value_is_rejected_with_the_legal_set(cls, field, vocab) -> None:
    """A generated script must learn the legal values from the error, not by trial."""
    for guess in PLAUSIBLE_GUESSES.get(field, ["__not_a_real_value__"]):
        if guess in vocab:
            continue
        with pytest.raises(ValueError) as exc:
            cls(**{field: guess})
        msg = str(exc.value)
        assert field in msg, f"{cls.__name__}.{field} error does not name the field: {msg}"
        for legal in sorted(vocab):
            assert legal in msg, f"{cls.__name__}.{field} error omits legal value {legal!r}: {msg}"


def test_natural_language_task_verbs_are_never_geometry() -> None:
    """Task verbs must not be accepted as contact modes -- they are not geometry."""
    for verb in ("pour", "transport_liquid", "mug_handle", "cup_handle", "pull_drawer", "push_button"):
        with pytest.raises(ValueError):
            R.ContactProposalParams(contact_mode=verb)


def test_every_vocabulary_is_discoverable_from_the_surface() -> None:
    """A generator must be able to ASK for the legal values, not guess them."""
    surface = describe_surface()
    vocabs = surface["vocabularies"]
    for name in ("CONTACT_MODES", "ARTICULATION_KINDS", "SCENE_IF_EXISTS",
                 "ENTITY_LIFECYCLE_STATES", "ENTITY_FOV_STATUSES",
                 "UNKNOWN_POLICIES", "CLEARANCE_DECISIONS"):
        assert name in vocabs, f"{name} is not discoverable via describe_surface()"
        assert vocabs[name], f"{name} is empty"


# ----------------------------------------------------------------------------------
# 2. A stale keyword must raise, never be silently dropped.
# ----------------------------------------------------------------------------------

PLANES = (_client.SceneHandle, _client.SceneWriter, _client.SceneQueries,
          _client.SceneViewer, _client.SceneWatcher, _client.SceneClient)


@pytest.mark.parametrize("cls", PLANES, ids=[c.__name__ for c in PLANES])
def test_no_public_method_accepts_arbitrary_keywords(cls) -> None:
    """A `**kwargs` escape hatch would let a generated call silently do nothing."""
    for name, fn in inspect.getmembers(cls, inspect.isfunction):
        if name.startswith("_"):
            continue
        sig = inspect.signature(fn)
        kinds = {p.kind for p in sig.parameters.values()}
        assert inspect.Parameter.VAR_KEYWORD not in kinds, (
            f"{cls.__name__}.{name} accepts **kwargs; a generated call could pass a stale "
            "keyword and have it silently ignored"
        )


def test_every_public_method_param_is_annotated() -> None:
    """Unannotated parameters are invisible to a generator and to a type checker."""
    for cls in PLANES:
        for name, fn in inspect.getmembers(cls, inspect.isfunction):
            if name.startswith("_"):
                continue
            for pname, p in inspect.signature(fn).parameters.items():
                if pname == "self":
                    continue
                assert p.annotation is not inspect.Parameter.empty, (
                    f"{cls.__name__}.{name}({pname}) has no annotation"
                )


# ----------------------------------------------------------------------------------
# 3. The surface description must not drift from the code.
# ----------------------------------------------------------------------------------


def test_surface_description_matches_the_real_methods() -> None:
    surface = describe_surface()
    for plane_name, cls in (
        ("handle", _client.SceneHandle), ("writer", _client.SceneWriter),
        ("queries", _client.SceneQueries), ("viewer", _client.SceneViewer),
        ("watcher", _client.SceneWatcher), ("client", _client.SceneClient),
    ):
        described = set(surface["planes"][plane_name]["methods"])
        # Plain methods, classmethods (bound methods on the class) and properties all
        # belong to the described surface; isfunction alone misses the last two.
        real = {
            n
            for n, o in inspect.getmembers(cls)
            if not n.startswith("_")
            and (inspect.isfunction(o) or inspect.ismethod(o) or isinstance(o, property))
        }
        assert described == real, f"{plane_name}: described {described ^ real} drift"


def test_surface_description_lists_every_layer0_dataclass() -> None:
    surface = describe_surface()
    described = set(surface["specs"]) | set(surface["receipts"])
    import importlib

    real = set()
    for mod_name in (
        "requests",
        "queries",
        "receipts",
        "robot",
        "types",
        "claims",
        "observations",
    ):
        mod = importlib.import_module(f"evidencescene.protocol.{mod_name}")
        for n in getattr(mod, "__all__", ()):
            obj = getattr(mod, n, None)
            if dataclasses.is_dataclass(obj) and isinstance(obj, type):
                real.add(n)
    assert described == real, f"surface description drift: {described ^ real}"


def test_surface_description_is_json_serializable() -> None:
    """A generator consumes this as data, so it must round-trip through JSON."""
    assert json.loads(json.dumps(describe_surface()))


# ----------------------------------------------------------------------------------
# 4. Nested payload keys must be visible even though they are not typed.
# ----------------------------------------------------------------------------------


def test_receipt_nested_payload_fields_are_reported() -> None:
    """A generator must be able to see which receipt fields are untyped mappings."""
    surface = describe_surface()
    reported = surface["nested_payload_fields"]
    assert "ContactProposalsReceipt" in reported
    for field in ("best_candidate", "candidates", "metrics"):
        assert field in reported["ContactProposalsReceipt"], (
            f"ContactProposalsReceipt.{field} is an untyped mapping but is not reported"
        )


def test_untyped_mapping_fields_are_flagged_not_hidden() -> None:
    """Every Mapping-typed receipt field must appear in the report -- no silent gaps."""
    surface = describe_surface()
    for rname, entry in surface["receipts"].items():
        for f in entry["fields"]:
            ann = f["annotation"]
            if "Mapping" in ann or "dict" in ann:
                assert f["name"] in surface["nested_payload_fields"].get(rname, []), (
                    f"{rname}.{f['name']} is an untyped mapping but not reported"
                )


# ----------------------------------------------------------------------------------
# Claim / find receipts must round-trip through JSON with their public types intact.
# ----------------------------------------------------------------------------------


def _scope():
    from evidencescene.protocol.claims import EffectorRef, QueryScope

    return QueryScope(
        predicate="Holds",
        bound_roles={"effector": EffectorRef("arm0", "ee0")},
        open_role="entity",
        open_role_type="EntityRef",
        search_domain="all objects this effector holds",
    )


def test_complete_matches_with_entity_members_round_trips_through_json() -> None:
    """A receipt carrying typed references must survive the daemon transport.

    Regression: `json.dumps(receipt.to_dict())` raised
    "Object of type EntityRef is not JSON serializable", and `bound_roles` carrying typed
    references had no wire schema at all.
    """
    from evidencescene.protocol.claims import CompleteMatches, EntityRef, decode_wire
    from evidencescene.protocol.types import SceneCursor

    member = EntityRef("s", 0, "cup")
    r = CompleteMatches(cursor=SceneCursor("s", 0, 1), scope=_scope(), matches=(member,))
    payload = json.loads(json.dumps(r.to_dict()))

    assert payload["kind"] == "complete"
    decoded = decode_wire(payload)
    assert decoded["matches"][0] == member, "scene/epoch identity must survive the round trip"
    from evidencescene.protocol.claims import EffectorRef

    assert isinstance(decoded["scope"]["bound_roles"]["effector"], EffectorRef)


def test_partial_matches_round_trip_with_reason_and_scope() -> None:
    from evidencescene.protocol.claims import EntityRef, PartialMatches, decode_wire
    from evidencescene.protocol.types import SceneCursor

    r = PartialMatches(
        cursor=SceneCursor("s", 0, 1),
        scope=_scope(),
        partial_reason="candidate_may_be_occluded",
        known_matches=(EntityRef("s", 0, "cup"),),
    )
    payload = json.loads(json.dumps(r.to_dict()))
    assert payload["partial_reason"] == "candidate_may_be_occluded"
    assert decode_wire(payload)["known_matches"][0] == EntityRef("s", 0, "cup")


def test_claim_receipt_requires_a_scope() -> None:
    """evaluate's receipt must carry the same scope guarantee as the find variants.

    Regression: ClaimReceipt.scope defaulted to an empty mapping, so an evaluate verdict
    had no declared search domain and "supported" was not checkable.
    """
    from evidencescene.protocol.claims import ClaimReceipt
    from evidencescene.protocol.types import SceneCursor

    with pytest.raises(TypeError):
        ClaimReceipt(cursor=SceneCursor("s", 0, 1))  # type: ignore[call-arg]

    r = ClaimReceipt(cursor=SceneCursor("s", 0, 1), scope=_scope(), status="supported")
    assert json.dumps(r.to_dict())
    with pytest.raises(ValueError):
        ClaimReceipt(cursor=SceneCursor("s", 0, 1), scope={}, status="supported")  # type: ignore[arg-type]
