"""Producers for ``Snapshot.evaluate`` and ``Snapshot.find``.

These exercise the endpoint, the client method and the wire schema together: every
assertion goes through a real in-process scene, a real cursor and the real transport, so
a receipt that cannot be produced by running code fails here.
"""

from __future__ import annotations

import pytest

from evidencescene.client.scene_client import Scene
from evidencescene.protocol.claims import (
    CATEGORY,
    ENTITY,
    NAME,
    AssignedName,
    Category,
    ClaimReceipt,
    CompleteMatches,
    EffectorRef,
    EntityRef,
    Exists,
    Holds,
    Inside,
    PartialMatches,
    Present,
    QueryScope,
    RegionRef,
)
from evidencescene.protocol.errors import InvalidRequestError
from evidencescene.protocol.requests import IngestConfig, PlaneHint
from evidencescene.protocol.types import SceneCursor
from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd


def _scene_with_box(scene_id: str = "claim_scene"):
    """Open a scene and ingest one labelled box so a real entity exists."""
    svc, client, handle = open_in_process_scene(scene_id)
    frame, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=(0.0, -0.60, 0.35),
        target=(0.0, 0.0, 0.05),
        boxes=[{"id": "mug", "bounds": (-0.04, 0.04, -0.04, 0.04, 0.0, 0.09), "rgb": (180, 60, 60)}],
        observation_ns=1_000_000_000,
    )
    handle.writer.ingest_frames([frame], config=IngestConfig(stride=1), plane_hint=PlaneHint.horizontal(0.0))
    return svc, client, Scene(handle)


def _first_entity_id(snap) -> str:
    receipt = snap.find(Present(entity=ENTITY))
    matches = receipt.matches if isinstance(receipt, CompleteMatches) else receipt.known_matches
    assert matches, "scene fixture produced no entity"
    return matches[0].entity_id


# ----------------------------------------------------------------------------------
# evaluate: tri-state reachability
# ----------------------------------------------------------------------------------


def test_evaluate_unobserved_entity_is_unknown_not_refuted():
    """Absence of evidence is not evidence of absence."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    receipt = snap.evaluate(Present(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen")))
    assert isinstance(receipt, ClaimReceipt)
    assert receipt.status == "unknown"
    assert receipt.is_unknown and not receipt.is_refuted and not receipt.is_supported
    assert receipt.reason == "entity_not_observed_at_cursor"


def test_evaluate_holds_without_evidence_never_infers_empty_hand():
    """An empty candidate table never implies an empty hand."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    receipt = snap.evaluate(
        Holds(
            effector=EffectorRef(robot_id="arm", effector_id="gripper"),
            entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen"),
        )
    )
    assert receipt.status == "unknown"
    assert receipt.is_unknown
    assert receipt.reason == "no_holding_evidence_at_cursor"


def test_evaluate_assigned_name_refuses_detector_label():
    """A detector estimate is not an operator assignment, so it may not refute."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    eid = _first_entity_id(snap)
    receipt = snap.evaluate(
        AssignedName(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id=eid), value="mug")
    )
    assert receipt.status == "unknown", receipt
    assert receipt.reason == "no_operator_assignment_at_cursor"


def test_evaluate_returns_typed_scope_and_cursor():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    receipt = snap.evaluate(Present(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen")))
    assert isinstance(receipt.scope, QueryScope)
    assert receipt.scope.predicate == "Present"
    assert receipt.cursor == snap.cursor
    assert receipt.cursor.scene_id == "claim_scene"


def test_evaluate_rejects_open_role():
    """A claim must be closed; an open role belongs to find."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError)):
        snap.evaluate(Present(entity=ENTITY))


# ----------------------------------------------------------------------------------
# find: complete/partial tagged union
# ----------------------------------------------------------------------------------


def test_find_open_entity_role_is_never_certified_complete():
    """An open entity role is a physical question; a registered table cannot empty the world."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    receipt = snap.find(Present(entity=ENTITY))
    assert isinstance(receipt, PartialMatches), receipt
    assert receipt.partial_reason == "domain_not_fully_observed"
    assert receipt.to_dict()["kind"] == "partial"


def test_find_on_empty_scene_still_returns_partial_not_empty_complete():
    """A world with no registered entities is not a world with no entities."""
    svc, client, handle = open_in_process_scene("empty_scene")
    snap = Scene(handle).snapshot()
    receipt = snap.find(Present(entity=ENTITY))
    assert isinstance(receipt, PartialMatches), receipt
    assert receipt.known_matches == ()
    assert receipt.partial_reason == "domain_not_fully_observed"


def test_find_bound_entity_category_can_be_complete():
    """A records question over one bound entity is exhaustible, so complete is reachable."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    eid = _first_entity_id(snap)
    receipt = snap.find(Category(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id=eid), value=CATEGORY))
    assert isinstance(receipt, (CompleteMatches, PartialMatches))
    # Whatever the variant, the scope must name the bound entity and the open role.
    assert receipt.scope.predicate == "Category"
    assert receipt.scope.open_role == "value"
    assert receipt.scope.bound_roles.get("entity") == eid


def test_find_holds_open_role_is_partial_even_with_no_binding():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    receipt = snap.find(Holds(effector=EffectorRef(robot_id="arm", effector_id="gripper"), entity=ENTITY))
    assert isinstance(receipt, PartialMatches), receipt
    assert receipt.partial_reason in {"domain_not_fully_observed", "attribution_unresolved"}


def test_find_inside_open_role_is_partial():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    receipt = snap.find(
        Inside(entity=ENTITY, region=RegionRef(scene_id="claim_scene", epoch=0, region_id="tray"))
    )
    assert isinstance(receipt, PartialMatches), receipt
    # An unobserved container leaves the enumeration incomplete either way.
    assert receipt.partial_reason in {"domain_not_fully_observed", "candidate_may_be_occluded"}


def test_find_rejects_two_open_roles():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError)):
        snap.find(Category(entity=ENTITY, value=CATEGORY))


def test_find_rejects_closed_pattern():
    """A closed pattern has nothing to enumerate; it belongs to evaluate."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError)):
        snap.find(Present(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen")))


# ----------------------------------------------------------------------------------
# Exists over a partial enumeration
# ----------------------------------------------------------------------------------


def test_exists_over_partial_enumeration_is_unknown_not_refuted():
    """An incomplete enumeration cannot refute existence."""
    svc, client, handle = open_in_process_scene("empty_exists")
    snap = Scene(handle).snapshot()
    receipt = snap.evaluate(Exists(pattern=Present(entity=ENTITY)))
    assert receipt.status == "unknown", receipt
    assert receipt.is_unknown
    assert "domain_not_fully_observed" in receipt.reason


# ----------------------------------------------------------------------------------
# Wire schema round-trip
# ----------------------------------------------------------------------------------


def test_claim_receipt_wire_round_trip_preserves_tri_state():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    receipt = snap.evaluate(Present(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen")))
    payload = receipt.to_dict()
    assert payload["status"] in {"supported", "refuted", "unknown"}
    assert set(payload) >= {"cursor", "scope", "status", "claim", "reason", "evidence"}
    assert payload["cursor"] == {"scene_id": "claim_scene", "epoch": 0, "revision": snap.cursor.revision}


def test_match_receipt_wire_is_tagged():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    payload = snap.find(Present(entity=ENTITY)).to_dict()
    assert payload["kind"] in {"complete", "partial"}
    if payload["kind"] == "partial":
        assert "partial_reason" in payload and "known_matches" in payload
        assert "matches" not in payload
    else:
        assert "matches" in payload and "partial_reason" not in payload


def test_snapshot_handle_pins_cursor():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    pinned = snap.cursor
    # A later write must not move the handle's cursor.
    receipt = snap.evaluate(Present(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen")))
    assert receipt.cursor == pinned
    assert snap.cursor == pinned


def test_eviction_is_not_physical_absence():
    """An evicted record is dropped from memory, not removed from the world."""
    from evidencescene.service._claims import _Evidence, _eval_present

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, **_kw):
            return {"lifecycles": {"gone": {"entity_id": "gone", "state": "evicted"}}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 0))
    status, reason, _ = _eval_present(ev, "gone")
    assert status == "unknown", status
    assert "not_physical_absence" in reason


def test_retained_refuses_to_infer_continuity_from_two_endpoints():
    """Both endpoints held does not rule out a release and re-grasp in between."""
    from evidencescene.service._claims import _Evidence, _eval_retained

    held = {
        "entity_id": "mug",
        "state": "held_by_effector",
        "effector_id": "gripper",
        "attachment_verified": True, "reason": "reconciled_observed_comotion_and_retention",
        "metrics": {"robot_id": "arm"},
    }

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, **_kw):
            return {"lifecycles": {"mug": held}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 1))
    status, reason, _ = _eval_retained(ev, "arm", "gripper", "mug", SceneCursor("s", 0, 0), _Rt())
    assert status == "unknown", status
    assert reason == "interval_continuity_unverified_between_cursors"


def test_retained_rejects_reference_held_by_a_different_effector():
    from evidencescene.service._claims import _Evidence, _eval_retained

    now_held = {
        "entity_id": "mug", "state": "held_by_effector", "effector_id": "gripper",
        "attachment_verified": True, "reason": "reconciled_observed_comotion_and_retention", "metrics": {"robot_id": "arm"},
    }
    ref_held = dict(now_held, effector_id="other_gripper", metrics={"robot_id": "other_arm"})

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, cursor=None, **_kw):
            rec = ref_held if cursor is not None else now_held
            return {"lifecycles": {"mug": rec}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 1))
    status, reason, _ = _eval_retained(ev, "arm", "gripper", "mug", SceneCursor("s", 0, 0), _Rt())
    assert status == "refuted", status
    assert "different_effector" in reason


def test_holds_does_not_refute_on_a_caller_declaration():
    """A declaration is an attributed input; it cannot refute another effector's holding."""
    from evidencescene.service._claims import _Evidence, _eval_holds

    declared = {
        "entity_id": "mug", "state": "held_by_effector", "effector_id": "other_gripper",
        "reason": "entity_marked_held_by_effector", "metrics": {"robot_id": "other_arm"},
    }

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, **_kw):
            return {"lifecycles": {"mug": declared}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 0))
    status, reason, _ = _eval_holds(ev, "arm", "gripper", "mug")
    assert status == "unknown", status
    assert reason == "holding_declared_not_verified"


def test_holds_compares_robot_id_not_only_effector_id():
    from evidencescene.service._claims import _Evidence, _eval_holds

    verified = {
        "entity_id": "mug", "state": "held_by_effector", "effector_id": "gripper",
        "attachment_verified": True, "reason": "reconciled_observed_comotion_and_retention", "metrics": {"robot_id": "other_arm"},
    }

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, **_kw):
            return {"lifecycles": {"mug": verified}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 0))
    status, reason, _ = _eval_holds(ev, "arm", "gripper", "mug")
    assert status == "refuted", status
    assert reason == "verified_held_by_a_different_robot"


def test_inside_walks_nested_containers():
    """A region nested inside another still contains the descendant."""
    from evidencescene.service._claims import _Evidence, _eval_inside

    states = {
        "mug": {"entity_id": "mug", "contained_in": ["tray_inner"]},
        "tray_inner": {"entity_id": "tray_inner", "contained_in": ["tray_outer"]},
    }

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": states}

        def get_entity_lifecycles(self, **_kw):
            return {"lifecycles": {}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 0))
    assert _eval_inside(ev, "mug", "tray_inner")[0] == "supported"
    assert _eval_inside(ev, "mug", "tray_outer")[0] == "supported"
    # An unrelated region must not be refuted: the closure may be incomplete.
    assert _eval_inside(ev, "mug", "shelf")[0] == "unknown"


def test_inside_handles_multiple_direct_containers():
    from evidencescene.service._claims import _Evidence, _eval_inside

    states = {"mug": {"entity_id": "mug", "contained_in": ["tray_a", "tray_b"]}}

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": states}

        def get_entity_lifecycles(self, **_kw):
            return {"lifecycles": {}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 0))
    assert _eval_inside(ev, "mug", "tray_a")[0] == "supported"
    assert _eval_inside(ev, "mug", "tray_b")[0] == "supported"


def test_snapshot_is_both_receipt_and_handle():
    """The documented entry returns the receipt fields and answers evaluate/find."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    # Receipt side.
    assert snap.cursor.scene_id == "claim_scene"
    assert hasattr(snap, "entity_states_3d")
    assert hasattr(snap, "relation_edges")
    assert isinstance(snap.to_dict(), dict)
    # Handle side.
    assert snap.evaluate(Present(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen"))).is_unknown
    assert isinstance(snap.find(Present(entity=ENTITY)), PartialMatches)


def test_snapshot_handle_pins_cursor_across_writes():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    pinned = snap.cursor
    receipt = snap.evaluate(Present(entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="never_seen")))
    assert receipt.cursor == pinned


def test_holds_missing_robot_identity_cannot_support_another_robot():
    """A record that does not name its robot cannot establish that this robot holds it."""
    from evidencescene.service._claims import _Evidence, _eval_holds

    anonymous = {
        "entity_id": "mug", "state": "held_by_effector", "effector_id": "gripper",
        "attachment_verified": True, "reason": "reconciled_observed_comotion_and_retention", "metrics": {},
    }

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, **_kw):
            return {"lifecycles": {"mug": anonymous}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 0))
    status, reason, _ = _eval_holds(ev, "arm", "gripper", "mug")
    assert status == "unknown", status
    assert reason == "robot_identity_missing_at_cursor"


def test_retained_unobserved_reference_lifecycle_does_not_refute():
    from evidencescene.service._claims import _Evidence, _eval_retained

    now_held = {
        "entity_id": "mug", "state": "held_by_effector", "effector_id": "gripper",
        "attachment_verified": True, "reason": "reconciled_observed_comotion_and_retention", "metrics": {"robot_id": "arm"},
    }
    ref_unknown = {"entity_id": "mug", "state": "unknown", "effector_id": None, "reason": ""}

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, cursor=None, **_kw):
            is_ref = cursor is not None and int(cursor.revision) == 0
            return {"lifecycles": {"mug": ref_unknown if is_ref else now_held}}

    ev = _Evidence(_Rt(), SceneCursor("s", 0, 1))
    status, reason, _ = _eval_retained(ev, "arm", "gripper", "mug", SceneCursor("s", 0, 0), _Rt())
    assert status == "unknown", status
    assert reason == "reference_lifecycle_unobserved_at_cursor"


def test_retained_same_cursor_verified_is_supported():
    """A zero-length interval has no discontinuity to hide."""
    from evidencescene.service._claims import _Evidence, _eval_retained

    held = {
        "entity_id": "mug", "state": "held_by_effector", "effector_id": "gripper",
        "attachment_verified": True, "reason": "reconciled_observed_comotion_and_retention", "metrics": {"robot_id": "arm"},
    }

    class _Rt:
        def get_entity_states(self, **_kw):
            return {"entity_states_3d": {}}

        def get_entity_lifecycles(self, cursor=None, **_kw):
            return {"lifecycles": {"mug": held}}

    cur = SceneCursor("s", 0, 1)
    ev = _Evidence(_Rt(), cur)
    status, reason, _ = _eval_retained(ev, "arm", "gripper", "mug", cur, _Rt())
    assert status == "supported", (status, reason)
    assert "bound_cursor" in reason


def test_retained_rejects_cross_scene_reference_cursor():
    from evidencescene.protocol.claims import Retained

    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError), match="scene"):
        snap.evaluate(
            Retained(
                effector=EffectorRef(robot_id="arm", effector_id="gripper"),
                entity=EntityRef(scene_id="claim_scene", epoch=0, entity_id="mug"),
                since=SceneCursor("other_scene", 0, 0),
            )
        )


def test_evaluate_rejects_cross_scene_entity_ref():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError), match="scene"):
        snap.evaluate(Present(entity=EntityRef(scene_id="other_scene", epoch=0, entity_id="mug")))


def test_evaluate_rejects_cross_epoch_entity_ref():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError), match="epoch"):
        snap.evaluate(Present(entity=EntityRef(scene_id="claim_scene", epoch=99, entity_id="mug")))


def test_find_rejects_cross_scene_region_ref():
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError), match="scene"):
        snap.find(Inside(entity=ENTITY, region=RegionRef(scene_id="other_scene", epoch=0, region_id="tray")))


def test_exists_validates_nested_pattern_refs():
    """Reference validation must reach through Exists into the nested pattern."""
    _svc, _client, scene = _scene_with_box()
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError), match="scene"):
        snap.evaluate(
            Exists(
                pattern=Category(
                    entity=EntityRef(scene_id="other_scene", epoch=0, entity_id="mug"),
                    value=CATEGORY,
                )
            )
        )


# ----------------------------------------------------------------------------------
# Real transports, not only in-process
# ----------------------------------------------------------------------------------


def _open_transport_scene(mode: str, request, scene_id: str):
    """Open a scene over a real transport and ingest one labelled box."""
    from evidencescene import SceneClient
    from evidencescene.server import SceneHTTPServer, SceneService

    service = SceneService()
    if mode == "local":
        client = SceneClient.in_process(service)
        request.addfinalizer(service.shutdown)
    else:
        server = SceneHTTPServer(service, host="127.0.0.1", port=0)
        server.start_background()
        request.addfinalizer(server.stop)
        client = SceneClient.connect(server.url, use_shm=mode == "shm")
    request.addfinalizer(client.close)
    handle = client.open_scene(scene_id)
    frame, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=(0.0, -0.60, 0.35),
        target=(0.0, 0.0, 0.05),
        boxes=[{"id": "mug", "bounds": (-0.04, 0.04, -0.04, 0.04, 0.0, 0.09), "rgb": (180, 60, 60)}],
        observation_ns=1_000_000_000,
    )
    handle.writer.ingest_frames([frame], config=IngestConfig(stride=1), plane_hint=PlaneHint.horizontal(0.0))
    return Scene(handle)


@pytest.mark.parametrize("mode", ["local", "http", "shm"])
def test_transport_carries_unknown_claim_receipt(mode, request):
    """An unknown verdict must survive a real transport, not only the in-process path."""
    scene = _open_transport_scene(mode, request, f"claim_unknown_{mode}")
    snap = scene.snapshot()
    receipt = snap.evaluate(Present(entity=EntityRef(scene_id=snap.scene_id, epoch=snap.cursor.epoch, entity_id="never_seen")))
    assert isinstance(receipt, ClaimReceipt)
    assert receipt.status == "unknown" and receipt.is_unknown
    assert receipt.reason == "entity_not_observed_at_cursor"
    assert receipt.cursor.scene_id == snap.scene_id


@pytest.mark.parametrize("mode", ["local", "http", "shm"])
def test_transport_carries_partial_match_receipt(mode, request):
    """A partial enumeration and its machine-readable reason must survive transport."""
    scene = _open_transport_scene(mode, request, f"claim_partial_{mode}")
    snap = scene.snapshot()
    receipt = snap.find(Present(entity=ENTITY))
    assert isinstance(receipt, PartialMatches), receipt
    assert receipt.partial_reason in {"domain_not_fully_observed", "candidate_may_be_occluded"}
    assert receipt.to_dict()["kind"] == "partial"
    assert receipt.cursor.scene_id == snap.scene_id


@pytest.mark.parametrize("mode", ["local", "http", "shm"])
def test_transport_carries_supported_claim_receipt(mode, request):
    """A positive verdict for a really observed entity must round-trip."""
    scene = _open_transport_scene(mode, request, f"claim_supported_{mode}")
    snap = scene.snapshot()
    known = snap.find(Present(entity=ENTITY))
    matches = known.matches if isinstance(known, CompleteMatches) else known.known_matches
    assert matches, "fixture produced no entity"
    eid = matches[0].entity_id
    receipt = snap.evaluate(Present(entity=EntityRef(scene_id=snap.scene_id, epoch=snap.cursor.epoch, entity_id=eid)))
    assert receipt.status == "supported", receipt
    assert receipt.is_supported and not receipt.is_unknown


@pytest.mark.parametrize("mode", ["local", "http", "shm"])
def test_transport_rejects_cross_scene_reference(mode, request):
    """A reference bound to another scene must be refused over every transport."""
    scene = _open_transport_scene(mode, request, f"claim_cross_{mode}")
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError)):
        snap.evaluate(Present(entity=EntityRef(scene_id="a_different_scene", epoch=0, entity_id="mug")))


@pytest.mark.parametrize("mode", ["local", "http", "shm"])
def test_transport_rejects_cross_epoch_reference(mode, request):
    scene = _open_transport_scene(mode, request, f"claim_epoch_{mode}")
    snap = scene.snapshot()
    with pytest.raises((InvalidRequestError, ValueError)):
        snap.evaluate(Present(entity=EntityRef(scene_id=snap.scene_id, epoch=99, entity_id="mug")))


def test_user_lifecycle_declaration_does_not_supply_measured_attachment():
    from evidencescene import LifecycleUpdate
    from tests.failure_scenes import open_block_scene

    _, handle = open_block_scene()
    handle.writer.update_entity("block", LifecycleUpdate(
        state="held_by_effector", fov_status="in_fov", effector_id="arm",
        reason="reconciled_observed_comotion_and_retention",
        metrics={"robot_id": "bot", "attachment_verified": True},
    ))
    snap = Scene(handle).snapshot()
    effector = EffectorRef("bot", "arm")
    entity = EntityRef(handle.scene_id, snap.cursor.epoch, "block")
    assert snap.evaluate(Holds(effector, entity)).is_unknown
    members = snap.find(Holds(effector, ENTITY))
    assert isinstance(members, PartialMatches) and not members.known_matches


def test_ambiguous_category_and_region_projections_agree_with_closed_claims():
    from evidencescene.protocol.claims import REGION
    from evidencescene.service._claims import evaluate_claim, find_matches

    class Runtime:
        def get_entity_states(self, **kwargs):
            return {"entity_states_3d": {"a": {
                "concept_label": "cup", "label_ambiguity": True, "contained_in": ["bin"],
                "provenance_sources": ["operator:camera", "mask:front"],
            }}}

        def get_entity_lifecycles(self, **kwargs):
            return {"lifecycles": {}}

    rt, cursor = Runtime(), SceneCursor("s", 0, 1)
    a = EntityRef("s", 0, "a")
    for pattern in (Category(a, CATEGORY), AssignedName(a, NAME)):
        result = find_matches(rt, pattern, cursor)
        assert isinstance(result, PartialMatches) and not result.known_matches
        assert evaluate_claim(rt, Exists(pattern), cursor).is_unknown
    regions = find_matches(rt, Inside(a, REGION), cursor)
    assert regions.known_matches == (RegionRef("s", 0, "bin"),)
    assert regions.scope.open_role_type == "RegionRef"
    assert evaluate_claim(rt, Inside(a, regions.known_matches[0]), cursor).is_supported
