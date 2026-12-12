"""ES-verified attachment evidence for query receipts.

A caller-declared binding is an attributed input; only EvidenceScene's own attachment
reconciliation writes ``attachment_verified``. Once that evidence exists at the queried cursor,
re-observing the contact faces cannot certify the grasp again, because the closed effector covers
exactly those faces.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

HELD_STATES = ("held_by_effector", "attached_to_effector")
REOBSERVATION_REASONS = (
    "opposing_handle_contacts_require_reobservation",
    "opposing_handle_contacts_unobservable_while_pad_space_occupied",
    "contact_region_unresolved",
)
VERIFIED_REASON = "attachment_verified_reobservation_not_required"


def verified_attachment_at(snapshot: Any, entity_id: str, robot_id: str, effector_id: str) -> dict[str, Any] | None:
    """Return lifecycle evidence when ES itself verified ``entity_id`` as held by this effector."""
    lifecycles = getattr(snapshot, "entity_lifecycles", None)
    if not isinstance(lifecycles, Mapping):
        return None
    record = lifecycles.get(str(entity_id))
    if record is None:
        return None

    def field(name: str, default: Any = None) -> Any:
        return record.get(name, default) if isinstance(record, Mapping) else getattr(record, name, default)

    if str(field("state", "") or "") not in HELD_STATES or field("attachment_verified") is not True:
        return None
    metrics = field("metrics") or {}
    bound_robot = str((metrics or {}).get("robot_id") or field("robot_id") or "")
    bound_effector = str(field("effector_id") or "")
    if not bound_robot or not bound_effector:
        return None
    if bound_robot != str(robot_id) or bound_effector != str(effector_id):
        return None
    return {
        "robot_id": bound_robot,
        "effector_id": bound_effector,
        "lifecycle_reason": str(field("reason") or ""),
        "attachment_evidence": (metrics or {}).get("attachment_evidence"),
    }


def suppress_reobservation_when_attachment_verified(
    verdict: Any, snapshot: Any, entity_id: str, robot_id: str, effector_id: str,
) -> Any:
    """Drop a reobservation demand that no view could satisfy once attachment is verified.

    The verdict stays ``unknown``: nothing certifies a NEW candidate at this cursor. What
    changes is that nothing is missing, no camera is requested, and the verified attachment
    evidence travels with the receipt.
    """
    if getattr(verdict, "reason", None) not in REOBSERVATION_REASONS:
        return verdict
    evidence = verified_attachment_at(snapshot, entity_id, robot_id, effector_id)
    if evidence is None:
        return verdict
    metrics = dict(getattr(verdict, "metrics", None) or {})
    metrics["verified_attachment"] = evidence
    return replace(verdict, reason=VERIFIED_REASON, missing_evidence=(), reobservation_hint=None, metrics=metrics)
