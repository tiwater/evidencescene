"""Producers for ``Snapshot.evaluate`` and ``Snapshot.find``.

The claim and match types live in :mod:`evidencescene.protocol.claims`. This module is the
only place that constructs a :class:`ClaimReceipt`, :class:`CompleteMatches` or
:class:`PartialMatches` from scene evidence, so the tri-state and enumeration contract is
exercised by real queries rather than being a design promise.

Epistemic rules this module holds to:

* A verdict is ``supported`` only from evidence at the bound cursor. A caller-reported
  binding, a commanded grasp target, or a detector estimate is not verification.
* ``refuted`` requires positive evidence of absence, not the absence of evidence. An
  entity that was never observed cannot be refuted as present.
* An empty candidate table never infers an empty hand or an empty domain. When the
  domain is not fully observed, ``find`` returns :class:`PartialMatches` with a
  machine-readable reason rather than an empty :class:`CompleteMatches`.
* A physical question is never silently rewritten as a registered-records question. When
  only registered records were consulted, the reason is ``registered_records_only``.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Mapping, Sequence

from evidencescene.protocol.claims import (
    CATEGORY,
    ENTITY,
    NAME,
    REGION,
    AssignedName,
    Category,
    ClaimReceipt,
    CompleteMatches,
    EffectorRef,
    EntityRef,
    Exists,
    Holds,
    Inside,
    MatchReceipt,
    PartialMatches,
    Present,
    Projection,
    QueryScope,
    RegionRef,
    Retained,
)
from evidencescene.protocol.errors import RevisionConflict
from evidencescene.protocol.types import SceneCursor

# Lifecycle states that mean "the effector carries this entity".
_HELD_STATES = frozenset({"held_by_effector", "attached_to_effector"})

# Lifecycle states that mean the entity was observed in the field of view.
_OBSERVED_STATES = frozenset({"in_fov_verified", "relocated_verified"})

# An evicted record alone cannot answer a question about physical presence.
_ABSENT_STATES = frozenset({"evicted", "removed"})

REASON_ENTITY_NOT_OBSERVED = "entity_not_observed_at_cursor"
REASON_NO_OPERATOR_ASSIGNMENT = "no_operator_assignment_at_cursor"
REASON_DECLARED_NOT_VERIFIED = "holding_declared_not_verified"
REASON_NO_HOLDING_EVIDENCE = "no_holding_evidence_at_cursor"
REASON_ROBOT_IDENTITY_MISSING = "robot_identity_missing_at_cursor"
REASON_REFERENCE_LIFECYCLE_UNOBSERVED = "reference_lifecycle_unobserved_at_cursor"
REASON_LABEL_AMBIGUOUS = "label_ambiguous_at_cursor"
REASON_LABEL_MISMATCH = "concept_label_differs"
REASON_CONTAINED = "contained_in_region"
REASON_TEMPORAL_UNAVAILABLE = "reference_cursor_evidence_unavailable"
REASON_INTERVAL_CONTINUITY_UNVERIFIED = "interval_continuity_unverified_between_cursors"


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _provenance(state: Mapping[str, Any]) -> tuple[str, ...]:
    raw = state.get("provenance_sources")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(v) for v in raw)
    return ()


class _Evidence:
    """Cursor-pinned entity states and lifecycles, read once per query."""

    def __init__(self, rt: Any, cursor: SceneCursor) -> None:
        self.cursor = cursor
        raw_states = rt.get_entity_states(cursor=cursor, expected_cursor=None)
        self.states: Mapping[str, Any] = _as_mapping(raw_states.get("entity_states_3d"))
        raw_lc = rt.get_entity_lifecycles(entity_id=None, states=None, cursor=cursor)
        self.lifecycles: Mapping[str, Any] = _as_mapping(raw_lc.get("lifecycles"))

    def state(self, entity_id: str) -> Mapping[str, Any]:
        return _as_mapping(self.states.get(entity_id))

    def lifecycle(self, entity_id: str) -> Mapping[str, Any]:
        return _as_mapping(self.lifecycles.get(entity_id))

    def known(self, entity_id: str) -> bool:
        return entity_id in self.states or entity_id in self.lifecycles

    def entity_ids(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.states) | set(self.lifecycles)))


def _entity_id_of(ref: Any) -> str | None:
    if isinstance(ref, EntityRef):
        return str(ref.entity_id)
    return None


def _region_id_of(ref: Any) -> str | None:
    if isinstance(ref, RegionRef):
        return str(ref.region_id)
    return None


def _scope_for(predicate: str, bound: Mapping[str, Any], open_role: str | None, open_type: str | None, domain: str) -> QueryScope:
    return QueryScope(
        predicate=predicate,
        bound_roles=dict(bound),
        open_role=open_role,
        open_role_type=open_type,
        search_domain=domain,
    )


# ----------------------------------------------------------------------------------
# Per-predicate evaluation
# ----------------------------------------------------------------------------------


def _eval_present(ev: _Evidence, entity_id: str) -> tuple[str, str, dict[str, Any]]:
    """``Present(entity)``: is this entity present at the bound cursor?

    Presence is read from measured observation evidence -- a lifecycle state, or a state
    record carrying verified visibility and an observing camera. An id that was never
    observed cannot be refuted, because it may simply be outside every field of view.
    """
    if not ev.known(entity_id):
        # Absence of evidence is not evidence of absence.
        return "unknown", REASON_ENTITY_NOT_OBSERVED, {}
    lc = ev.lifecycle(entity_id)
    state = str(lc.get("state") or "")
    if state in _ABSENT_STATES:
        # Eviction drops a record from the engine's memory. It is not evidence that the
        # object left the world, so it may never refute presence.
        return "unknown", f"lifecycle_state_{state}_is_not_physical_absence", {"lifecycle_state": state}
    if (state in _OBSERVED_STATES or lc.get("attachment_verified") is True) and lc.get("fov_status") == "in_fov":
        return "supported", f"lifecycle_state_{state}_in_fov", {
            "lifecycle_state": state,
            "fov_status": "in_fov",
        }

    st = ev.state(entity_id)
    visibility = str(st.get("visibility") or "")
    cams = st.get("observing_camera_ids")
    has_cam = isinstance(cams, Sequence) and not isinstance(cams, (str, bytes)) and len(cams) > 0
    evidence = {"visibility": visibility, "observing_camera_ids": list(cams) if has_cam else []}
    if visibility == "verified" and has_cam:
        return "supported", "verified_visibility_with_observing_camera", evidence
    return "unknown", f"visibility_{visibility or 'unknown'}", evidence


def _eval_category(ev: _Evidence, entity_id: str, value: str) -> tuple[str, str, dict[str, Any]]:
    """``Category(entity, value)``: does the detector-estimated category equal ``value``?"""
    st = ev.state(entity_id)
    if not st:
        return "unknown", REASON_ENTITY_NOT_OBSERVED, {}
    label = st.get("concept_label")
    if label is None or not str(label).strip():
        return "unknown", "no_concept_label_at_cursor", {}
    if bool(st.get("label_ambiguity")):
        # A detector-category and an operator-category that disagree are indistinguishable
        # here, so neither may certify.
        return "unknown", REASON_LABEL_AMBIGUOUS, {"concept_label": str(label)}
    label_s = str(label).strip()
    evidence = {"concept_label": label_s, "provenance_sources": list(_provenance(st))}
    if label_s == str(value).strip():
        return "supported", "concept_label_matches", evidence
    return "refuted", REASON_LABEL_MISMATCH, evidence


def _eval_assigned_name(ev: _Evidence, entity_id: str, value: str) -> tuple[str, str, dict[str, Any]]:
    """``AssignedName(entity, value)``: operator-assigned name, distinct from observed text.

    A detector/mask label is not an operator assignment. When only detector provenance
    exists, the honest verdict is ``unknown``, not ``refuted``.
    """
    st = ev.state(entity_id)
    if not st:
        return "unknown", REASON_ENTITY_NOT_OBSERVED, {}
    # Current entity records contain category labels and observation provenance.
    # Neither is a name assignment to this instance.
    return "unknown", REASON_NO_OPERATOR_ASSIGNMENT, {"provenance_sources": list(_provenance(st))}


def _observed_separation(lc: Mapping[str, Any], robot_id: str, effector_id: str, cursor: SceneCursor) -> bool:
    metrics = _as_mapping(lc.get("metrics"))
    return (lc.get("separation_verified") is True and lc.get("last_verified_cursor") == cursor.to_dict()
            and metrics.get("invalidated_robot_id") == robot_id
            and metrics.get("invalidated_effector_id") == effector_id)


def _eval_holds(ev: _Evidence, robot_id: str, effector_id: str, entity_id: str) -> tuple[str, str, dict[str, Any]]:
    """``Holds(effector, entity)``: does this effector actually hold this entity?

    A caller-declared binding does not certify ``supported``; only ES's own attachment
    reconciliation does. A missing binding never implies an empty hand.
    """
    lc = ev.lifecycle(entity_id)
    if not lc:
        return "unknown", REASON_NO_HOLDING_EVIDENCE, {"robot_id": robot_id, "effector_id": effector_id}
    state = str(lc.get("state") or "")
    bound_eff = str(lc.get("effector_id") or "")
    reason = str(lc.get("reason") or "")
    evidence = {"lifecycle_state": state, "effector_id": bound_eff, "reason": reason}
    if _observed_separation(lc, robot_id, effector_id, ev.cursor):
        return "refuted", "observed_effector_separation", evidence
    if state not in _HELD_STATES:
        # Not held according to the record. That does not refute holding: the effector may
        # be self-occluded, or the entity may be out of view.
        return "unknown", f"lifecycle_state_{state or 'unknown'}", evidence
    if lc.get("attachment_verified") is not True:
        # A caller declaration is an attributed input, not an observation. It cannot
        # certify holding, and it cannot refute another effector's holding either.
        return "unknown", REASON_DECLARED_NOT_VERIFIED, evidence
    metrics = _as_mapping(lc.get("metrics"))
    bound_robot = str(metrics.get("robot_id") or lc.get("robot_id") or "")
    if bound_eff != effector_id:
        return "refuted", "verified_held_by_a_different_effector", {**evidence, "robot_id": bound_robot}
    if not bound_robot:
        # A record that does not name its robot cannot establish that THIS robot holds it.
        return "unknown", REASON_ROBOT_IDENTITY_MISSING, {**evidence, "robot_id": ""}
    if bound_robot != robot_id:
        return "refuted", "verified_held_by_a_different_robot", {**evidence, "robot_id": bound_robot}
    return "supported", "reconciled_attachment", {**evidence, "robot_id": bound_robot,
                                                 "attachment_evidence": metrics.get("attachment_evidence")}


def _direct_containers(st: Mapping[str, Any]) -> tuple[str, ...]:
    """Every container id recorded for this entity.

    ``contained_in`` is a list, because an entity can sit in several containers at once
    (for example a part resting across two trays).
    """
    raw = st.get("contained_in")
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        rid = raw.get("region_id") or raw.get("parent_id")
        return (str(rid),) if rid else ()
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(v) for v in raw if str(v).strip())
    return (str(raw),) if str(raw).strip() else ()


def _container_closure(ev: _Evidence, entity_id: str) -> tuple[str, ...]:
    """Transitive containment closure, so a nested region still contains its descendants."""
    seen: list[str] = []
    frontier = [entity_id]
    visited = {entity_id}
    while frontier:
        cur = frontier.pop()
        for parent in _direct_containers(ev.state(cur)):
            if parent not in visited:
                visited.add(parent)
                seen.append(parent)
                frontier.append(parent)
    return tuple(seen)


def _eval_inside(ev: _Evidence, entity_id: str, region_id: str) -> tuple[str, str, dict[str, Any]]:
    """``Inside(entity, region)``: is the entity inside the named region?

    Direct containment is positive evidence. Its absence is not: a container may be
    unobserved, and a region's own ancestors may not be visible from this cursor, so the
    closure cannot be shown complete. The verdict is therefore ``supported`` or
    ``unknown``, never ``refuted``.
    """
    st = ev.state(entity_id)
    if not st:
        return "unknown", REASON_ENTITY_NOT_OBSERVED, {}
    direct = _direct_containers(st)
    if not direct:
        return "unknown", "no_containment_evidence_at_cursor", {"contained_in": []}
    closure = _container_closure(ev, entity_id)
    evidence = {"contained_in": list(direct), "container_closure": list(closure)}
    if region_id in closure:
        return "supported", REASON_CONTAINED, evidence
    return "unknown", "region_not_in_observed_containment_closure", evidence


def _eval_retained(
    ev: _Evidence,
    robot_id: str,
    effector_id: str,
    entity_id: str,
    since: SceneCursor,
    rt: Any,
) -> tuple[str, str, dict[str, Any]]:
    """``Retained(effector, entity, since)``: held CONTINUOUSLY since the reference cursor.

    Two endpoints both showing "held" do not establish continuous holding: the entity may
    have been released and re-grasped in between. Continuity is therefore never inferred
    from endpoints alone. The reference endpoint must name the same robot and effector and
    must itself be verified; when the interval cannot be shown uninterrupted, the verdict
    is ``unknown`` rather than ``supported``.
    """
    now_status, now_reason, now_ev = _eval_holds(ev, robot_id, effector_id, entity_id)
    if now_status == "refuted" or (since == ev.cursor and now_status != "supported"):
        return now_status, now_reason, now_ev
    try:
        ref_raw = rt.get_entity_lifecycles(entity_id=None, states=None, cursor=since)
    except RevisionConflict:
        return "unknown", REASON_TEMPORAL_UNAVAILABLE, {"since": since.to_dict()}
    ref_lc = _as_mapping(_as_mapping(ref_raw).get("lifecycles")).get(entity_id)
    if not ref_lc:
        return "unknown", REASON_TEMPORAL_UNAVAILABLE, {"since": since.to_dict()}
    ref_lc = _as_mapping(ref_lc)
    ref_state = str(ref_lc.get("state") or "")
    ref_reason = str(ref_lc.get("reason") or "")
    ref_eff = str(ref_lc.get("effector_id") or "")
    ref_metrics = _as_mapping(ref_lc.get("metrics"))
    ref_robot = str(ref_metrics.get("robot_id") or ref_lc.get("robot_id") or "")
    evidence = {
        "since": since.to_dict(),
        "reference_state": ref_state,
        "reference_reason": ref_reason,
        "reference_effector_id": ref_eff,
        "reference_robot_id": ref_robot,
    }
    if since == ev.cursor:
        # A zero-length interval has no discontinuity to hide, so a verified endpoint
        # settles the claim without an interval scan.
        if ref_lc.get("attachment_verified") is True and ref_eff == effector_id and ref_robot == robot_id:
            return "supported", "held_at_reference_cursor_which_is_the_bound_cursor", evidence
        return "unknown", REASON_INTERVAL_CONTINUITY_UNVERIFIED, evidence
    if _observed_separation(ref_lc, robot_id, effector_id, since):
        return "refuted", "observed_separation_in_interval", {**evidence, "separation_cursor": since.to_dict()}
    if ref_state not in _HELD_STATES:
        # A visible/relocated object can still be held; eviction is not a separation measurement.
        return "unknown", REASON_REFERENCE_LIFECYCLE_UNOBSERVED, evidence
    if ref_lc.get("attachment_verified") is not True:
        return "unknown", REASON_DECLARED_NOT_VERIFIED, evidence
    if ref_eff != effector_id or (ref_robot and ref_robot != robot_id):
        return "refuted", "held_by_a_different_effector_at_reference_cursor", evidence
    if not ref_robot:
        return "unknown", REASON_ROBOT_IDENTITY_MISSING, evidence
    # Walk the pinned history. Every edge must be a newly measured contact and
    # co-motion pair. Repeated lifecycle records and observations spanning a
    # missing revision cannot supply a link.
    gap = None
    missing_measurement = "interior_contact_observation"
    anchor = _as_mapping(ref_metrics.get("attachment_evidence"))
    anchor_times = anchor.get("exposure_interval_ns")
    anchor_fresh = (anchor.get("after_cursor") == since.to_dict()
                    and isinstance(anchor_times, (list, tuple)) and len(anchor_times) == 2
                    and all(type(t) is int for t in anchor_times) and anchor_times[1] > anchor_times[0])
    previous_time = anchor_times[1] if anchor_fresh else None
    previous_period = anchor_times[1] - anchor_times[0] if anchor_fresh else None
    first_time = None
    max_gap_ns = 0
    clock = anchor.get("clock_id") if anchor_fresh else None
    for rev in range(since.revision + 1, ev.cursor.revision + 1):
        cur = SceneCursor(since.scene_id, since.epoch, rev)
        if cur == ev.cursor:
            lc = ev.lifecycle(entity_id)
        else:
            try:
                data = rt.get_entity_lifecycles(entity_id=entity_id, states=None, cursor=cur)
            except RevisionConflict:
                return "unknown", REASON_TEMPORAL_UNAVAILABLE, {**evidence, "missing_cursor": cur.to_dict()}
            lc = _as_mapping(data.get("lifecycle"))

        metrics = _as_mapping(lc.get("metrics"))
        if _observed_separation(lc, robot_id, effector_id, cur):
            return "refuted", "observed_separation_in_interval", {**evidence, "separation_cursor": cur.to_dict()}
        sample = _as_mapping(metrics.get("attachment_evidence"))
        times = sample.get("exposure_interval_ns")
        previous = SceneCursor(cur.scene_id, cur.epoch, rev - 1)
        measured = (
            lc.get("attachment_verified") is True and lc.get("state") in _HELD_STATES
            and sample.get("robot_id") == robot_id and sample.get("effector_id") == effector_id
            and sample.get("entity_id") == entity_id
            and sample.get("distinguished_from_pushing_by") == "remeasured_contact_and_relative_pose"
            and sample.get("before_cursor") == previous.to_dict()
            and sample.get("after_cursor") == cur.to_dict() and sample.get("clock_id")
            and isinstance(times, (list, tuple)) and len(times) == 2
            and all(type(t) is int for t in times) and times[0] < times[1]
        )
        if not measured:
            if gap is None:
                gap = cur.to_dict()
                missing_measurement = "synchronized_target_contact_and_relative_pose"
            continue
        period = times[1] - times[0]
        if previous_time is not None and (
            previous_time != times[0] or clock != sample["clock_id"]
            or max(previous_period, period) >= 2 * min(previous_period, period)
        ):
            # A discontinuity of at least a full local sample interval may hide
            # a dropped exposure. Do not bridge it on co-motion endpoints alone.
            if gap is None:
                gap = cur.to_dict()
                missing_measurement = "uninterrupted_sensor_sampling"
        if first_time is None:
            first_time = times[0]
        max_gap_ns = max(max_gap_ns, period)
        previous_time, previous_period, clock = times[1], period, sample["clock_id"]
    if now_status != "supported":
        return now_status, now_reason, {**now_ev, "unverified_cursor": gap or ev.cursor.to_dict()}
    if gap or ev.cursor.revision - since.revision < 2:
        return "unknown", REASON_INTERVAL_CONTINUITY_UNVERIFIED, {
            **evidence, "unverified_cursor": gap or ev.cursor.to_dict(), "missing_evidence": missing_measurement,
        }
    return "supported", "measured_contact_and_comotion_through_interval", {
        **evidence, "through": ev.cursor.to_dict(), "clock_id": clock,
        "measured_intervals": ev.cursor.revision - since.revision,
        "exposure_interval_ns": [first_time, previous_time], "max_sample_gap_ns": max_gap_ns,
    }


# ----------------------------------------------------------------------------------
# Public producers
# ----------------------------------------------------------------------------------


def _validate_refs(value: Any, cursor: SceneCursor, _depth: int = 0) -> None:
    """Reject any reference bound to a different scene or epoch.

    A reference is a claim about a specific world generation. Evaluating it against a
    snapshot from another scene or another epoch would answer a question the caller did
    not ask, so the mismatch is rejected rather than silently reinterpreted. The walk
    covers nested patterns, including ``Exists`` and a ``Retained`` reference cursor.
    """
    if _depth > 8:
        raise ValueError("claim nesting is too deep to validate")
    if isinstance(value, (EntityRef, RegionRef)):
        if value.scene_id != cursor.scene_id:
            raise ValueError(
                f"{type(value).__name__} is bound to scene {value.scene_id!r} but this snapshot is "
                f"scene {cursor.scene_id!r}; a cross-scene reference cannot be evaluated here"
            )
        if value.epoch != cursor.epoch:
            raise ValueError(
                f"{type(value).__name__} is bound to epoch {value.epoch} but this snapshot is epoch "
                f"{cursor.epoch}; a reference from another epoch cannot be evaluated here"
            )
        return
    if isinstance(value, Exists):
        _validate_refs(value.pattern, cursor, _depth + 1)
        return
    if isinstance(value, Retained):
        if value.since.scene_id != cursor.scene_id:
            raise ValueError(
                f"Retained.since is bound to scene {value.since.scene_id!r} but this snapshot is "
                f"scene {cursor.scene_id!r}"
            )
        if value.since.revision > cursor.revision:
            raise ValueError("Retained.since cannot follow the selected snapshot")
        if value.since.epoch != cursor.epoch:
            raise ValueError(
                f"Retained.since is bound to epoch {value.since.epoch} but this snapshot is epoch "
                f"{cursor.epoch}"
            )
        _validate_refs(value.entity, cursor, _depth + 1)
        return
    if isinstance(value, (Holds, Inside, Category, AssignedName, Present)):
        for f in fields(value):
            _validate_refs(getattr(value, f.name), cursor, _depth + 1)
        return


def evaluate_claim(rt: Any, claim: Any, cursor: SceneCursor) -> ClaimReceipt:
    """Produce a :class:`ClaimReceipt` for ``claim`` from evidence at ``cursor``."""
    _validate_refs(claim, cursor)
    ev = _Evidence(rt, cursor)

    if isinstance(claim, Exists):
        pattern = claim.pattern
        receipt = find_matches(rt, pattern, cursor)
        if isinstance(receipt, CompleteMatches):
            status = "supported" if receipt.matches else "refuted"
            reason = "exists_over_complete_enumeration" if receipt.matches else "no_match_in_complete_enumeration"
            return ClaimReceipt(
                cursor=cursor,
                scope=receipt.scope,
                status=status,
                claim={"predicate": "Exists", "pattern": type(pattern).__name__},
                reason=reason,
                evidence=receipt.evidence,
            )
        # A partial enumeration cannot refute existence, and cannot certify it either
        # unless a match was already found.
        status = "supported" if receipt.known_matches else "unknown"
        return ClaimReceipt(
            cursor=cursor,
            scope=receipt.scope,
            status=status,
            claim={"predicate": "Exists", "pattern": type(pattern).__name__},
            reason=f"exists_over_partial_enumeration:{receipt.partial_reason}",
            evidence=receipt.evidence,
            reobservation_hint={"partial_reason": receipt.partial_reason},
        )

    if isinstance(claim, Holds):
        eff = claim.effector
        if not isinstance(eff, EffectorRef):
            raise ValueError("Holds.effector must be an EffectorRef")
        eid = _entity_id_of(claim.entity)
        if eid is None:
            raise ValueError("evaluate requires a closed claim; Holds.entity must be an EntityRef")
        status, reason, evidence = _eval_holds(ev, eff.robot_id, eff.effector_id, eid)
        return ClaimReceipt(
            cursor=cursor,
            scope=_scope_for("Holds", {"effector": eff.to_dict(), "entity": eid}, None, None, "entities the effector actually holds"),
            status=status,
            claim={"predicate": "Holds", "effector": eff.to_dict(), "entity": eid},
            reason=reason,
            evidence=(evidence,) if evidence else (),
        )

    if isinstance(claim, Present):
        eid = _entity_id_of(claim.entity)
        if eid is None:
            raise ValueError("evaluate requires a closed claim; Present.entity must be an EntityRef")
        status, reason, evidence = _eval_present(ev, eid)
        return ClaimReceipt(
            cursor=cursor,
            scope=_scope_for("Present", {"entity": eid}, None, None, "entities present at the bound cursor"),
            status=status,
            claim={"predicate": "Present", "entity": eid},
            reason=reason,
            evidence=(evidence,) if evidence else (),
        )

    if isinstance(claim, Category):
        eid = _entity_id_of(claim.entity)
        if eid is None or not isinstance(claim.value, str):
            raise ValueError("evaluate requires a closed claim; Category needs EntityRef and str value")
        status, reason, evidence = _eval_category(ev, eid, claim.value)
        return ClaimReceipt(
            cursor=cursor,
            scope=_scope_for("Category", {"entity": eid, "value": claim.value}, None, None, "detector-estimated categories"),
            status=status,
            claim={"predicate": "Category", "entity": eid, "value": claim.value},
            reason=reason,
            evidence=(evidence,) if evidence else (),
        )

    if isinstance(claim, AssignedName):
        eid = _entity_id_of(claim.entity)
        if eid is None or not isinstance(claim.value, str):
            raise ValueError("evaluate requires a closed claim; AssignedName needs EntityRef and str value")
        status, reason, evidence = _eval_assigned_name(ev, eid, claim.value)
        return ClaimReceipt(
            cursor=cursor,
            scope=_scope_for("AssignedName", {"entity": eid, "value": claim.value}, None, None, "operator-assigned names"),
            status=status,
            claim={"predicate": "AssignedName", "entity": eid, "value": claim.value},
            reason=reason,
            evidence=(evidence,) if evidence else (),
        )

    if isinstance(claim, Inside):
        eid = _entity_id_of(claim.entity)
        rid = _region_id_of(claim.region)
        if eid is None or rid is None:
            raise ValueError("evaluate requires a closed claim; Inside needs EntityRef and RegionRef")
        status, reason, evidence = _eval_inside(ev, eid, rid)
        return ClaimReceipt(
            cursor=cursor,
            scope=_scope_for("Inside", {"entity": eid, "region": rid}, None, None, "region containment at the bound cursor"),
            status=status,
            claim={"predicate": "Inside", "entity": eid, "region": rid},
            reason=reason,
            evidence=(evidence,) if evidence else (),
        )

    if isinstance(claim, Retained):
        eff = claim.effector
        if not isinstance(eff, EffectorRef):
            raise ValueError("Retained.effector must be an EffectorRef")
        eid = _entity_id_of(claim.entity)
        if eid is None:
            raise ValueError("evaluate requires a closed claim; Retained.entity must be an EntityRef")
        status, reason, evidence = _eval_retained(ev, eff.robot_id, eff.effector_id, eid, claim.since, rt)
        return ClaimReceipt(
            cursor=cursor,
            scope=_scope_for("Retained", {"effector": eff.to_dict(), "entity": eid, "since": claim.since.to_dict()}, None, None, "continuous holding since the reference cursor"),
            status=status,
            claim={"predicate": "Retained", "effector": eff.to_dict(), "entity": eid, "since": claim.since.to_dict()},
            reobservation_hint={
                "cursor": evidence.get("unverified_cursor", evidence.get("missing_cursor", claim.since.to_dict())),
                "missing_evidence": evidence.get("missing_evidence", reason),
                "reason": "Inspect the recorded contact and target observations at this cursor, or start a new measured interval.",
            } if status == "unknown" else None,
            reason=reason,
            evidence=(evidence,) if evidence else (),
        )

    raise ValueError(f"unsupported claim type for evaluate: {type(claim).__name__}")


def find_matches(rt: Any, pattern: Any, cursor: SceneCursor) -> MatchReceipt:
    """Produce a :class:`CompleteMatches` or :class:`PartialMatches` for ``pattern``.

    The open role determines the enumeration. Whenever the domain is not fully observed
    at the bound cursor, the result is :class:`PartialMatches` with a machine-readable
    reason -- never a narrowed :class:`CompleteMatches`.
    """
    _validate_refs(pattern, cursor)
    ev = _Evidence(rt, cursor)
    matches: list[Any] = []
    evidence: list[Mapping[str, Any]] = []
    partial_reason: str | None = None
    domain = ""

    if isinstance(pattern, Present):
        if not isinstance(pattern.entity, Projection):
            raise ValueError("find requires an open role; Present.entity must be the ENTITY projection")
        domain = "entities present in the world at the bound cursor"
        for eid in ev.entity_ids():
            status, reason, evd = _eval_present(ev, eid)
            if status == "supported":
                matches.append(EntityRef(scene_id=cursor.scene_id, epoch=cursor.epoch, entity_id=eid))
                if evd:
                    evidence.append({"entity_id": eid, "reason": reason, **evd})
            elif status == "unknown":
                partial_reason = partial_reason or "candidate_may_be_occluded"
        # An open entity role is a physical question. Enumerating the registered table
        # proves traversal, not that the world holds nothing more, so the domain is never
        # certified exhaustive here -- not even when the table is empty.
        partial_reason = partial_reason or "domain_not_fully_observed"

    elif isinstance(pattern, Holds):
        if not isinstance(pattern.effector, EffectorRef):
            raise ValueError("Holds.effector must be bound to an EffectorRef for find")
        if not isinstance(pattern.entity, Projection):
            raise ValueError("find requires an open role; Holds.entity must be the ENTITY projection")
        domain = "all entities the effector actually holds in the world at the bound cursor"
        eff = pattern.effector
        for eid in ev.entity_ids():
            lc = ev.lifecycle(eid)
            if str(lc.get("state") or "") in _HELD_STATES and str(lc.get("effector_id") or "") == eff.effector_id:
                status, reason, evd = _eval_holds(ev, eff.robot_id, eff.effector_id, eid)
                if status == "supported":
                    matches.append(EntityRef(scene_id=cursor.scene_id, epoch=cursor.epoch, entity_id=eid))
                    if evd:
                        evidence.append({"entity_id": eid, "reason": reason, **evd})
                else:
                    # A declared-but-unverified binding may still be a true member.
                    partial_reason = partial_reason or "attribution_unresolved"
        # An unidentified additional payload can coexist with a verified member.
        partial_reason = partial_reason or "domain_not_fully_observed"

    elif isinstance(pattern, Category):
        entity_open = isinstance(pattern.entity, Projection)
        value_open = isinstance(pattern.value, Projection)
        if entity_open == value_open:
            raise ValueError("find requires exactly one open role in Category")
        if entity_open:
            if pattern.value is None or not isinstance(pattern.value, str):
                raise ValueError("Category.value must be bound to a str for find")
            domain = "entities in the world whose detector-estimated category equals the bound value"
            for eid in ev.entity_ids():
                status, reason, evd = _eval_category(ev, eid, pattern.value)
                if status == "supported":
                    matches.append(EntityRef(scene_id=cursor.scene_id, epoch=cursor.epoch, entity_id=eid))
                    if evd:
                        evidence.append({"entity_id": eid, "reason": reason, **evd})
                elif status == "unknown":
                    partial_reason = partial_reason or "candidate_may_be_occluded"
            # An open entity role is physical; the registered table cannot certify it empty.
            partial_reason = partial_reason or "domain_not_fully_observed"
        else:
            eid = _entity_id_of(pattern.entity)
            if eid is None:
                raise ValueError("Category.entity must be an EntityRef when value is open")
            domain = "detector-estimated categories supported for the bound entity"
            st = ev.state(eid)
            label = st.get("concept_label")
            if label is None or not str(label).strip():
                partial_reason = "domain_not_fully_observed"
            elif bool(st.get("label_ambiguity")):
                partial_reason = "attribution_unresolved"
            else:
                matches.append(str(label).strip())
                evidence.append({"entity_id": eid, "concept_label": str(label).strip()})

    elif isinstance(pattern, AssignedName):
        if not isinstance(pattern.entity, EntityRef):
            raise ValueError("AssignedName.entity must be an EntityRef for find")
        if not isinstance(pattern.value, Projection):
            raise ValueError("find requires an open role; AssignedName.value must be the NAME projection")
        domain = "operator-assigned names for the bound entity"
        partial_reason = "registered_records_only"

    elif isinstance(pattern, Inside):
        if isinstance(pattern.entity, EntityRef) and pattern.region == REGION:
            eid = pattern.entity.entity_id
            domain = "regions containing the bound entity at the cursor"
            for rid in _container_closure(ev, eid):
                matches.append(RegionRef(cursor.scene_id, cursor.epoch, rid))
                evidence.append({"entity_id": eid, "region_id": rid})
        elif pattern.entity == ENTITY and isinstance(pattern.region, RegionRef):
            rid = pattern.region.region_id
            domain = "entities inside the bound region in the world at the bound cursor"
            for eid in ev.entity_ids():
                status, reason, evd = _eval_inside(ev, eid, rid)
                if status == "supported":
                    matches.append(EntityRef(scene_id=cursor.scene_id, epoch=cursor.epoch, entity_id=eid))
                    if evd:
                        evidence.append({"entity_id": eid, "reason": reason, **evd})
                elif status == "unknown":
                    partial_reason = partial_reason or "candidate_may_be_occluded"
        else:
            raise ValueError("find requires exactly one open role in Inside")
        # An open entity role cannot be certified exhaustive from the registered table.
        partial_reason = partial_reason or "domain_not_fully_observed"

    else:
        raise ValueError(f"unsupported pattern type for find: {type(pattern).__name__}")

    bound: dict[str, Any] = {}
    open_role: str | None = None
    open_type: str | None = None
    if isinstance(pattern, Present):
        open_role, open_type = "entity", ENTITY.value_type
    elif isinstance(pattern, Holds):
        bound["effector"] = pattern.effector.to_dict()
        open_role, open_type = "entity", ENTITY.value_type
    elif isinstance(pattern, Category):
        if isinstance(pattern.entity, Projection):
            bound["value"] = pattern.value
            open_role, open_type = "entity", ENTITY.value_type
        else:
            bound["entity"] = pattern.entity.entity_id
            open_role, open_type = "value", CATEGORY.value_type
    elif isinstance(pattern, AssignedName):
        bound["entity"] = pattern.entity.entity_id
        open_role, open_type = "value", NAME.value_type
    elif isinstance(pattern, Inside):
        if pattern.region == REGION:
            bound["entity"] = pattern.entity.entity_id
            open_role, open_type = "region", REGION.value_type
        else:
            bound["region"] = _region_id_of(pattern.region)
            open_role, open_type = "entity", ENTITY.value_type

    scope = _scope_for(type(pattern).__name__, bound, open_role, open_type, domain)

    if partial_reason is not None:
        return PartialMatches(
            cursor=cursor,
            scope=scope,
            partial_reason=partial_reason,
            known_matches=tuple(matches),
            evidence=tuple(evidence),
        )
    return CompleteMatches(cursor=cursor, scope=scope, matches=tuple(matches), evidence=tuple(evidence))
