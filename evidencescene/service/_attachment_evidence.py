"""ES-verified attachment evidence for query receipts.

A caller-declared binding is an attributed input; only EvidenceScene's own attachment
reconciliation writes ``attachment_verified``. Once that evidence exists at the queried cursor,
re-observing the contact faces cannot certify the grasp again, because the closed effector covers
exactly those faces.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from evidencescene.spatial_state.attachments import verified_attachment_at

REOBSERVATION_REASONS = (
    "opposing_handle_contacts_require_reobservation",
    "opposing_handle_contacts_unobservable_while_pad_space_occupied",
    "contact_region_unresolved",
)
VERIFIED_REASON = "attachment_verified_reobservation_not_required"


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
