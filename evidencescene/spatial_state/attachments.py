"""Shared instance and owner evidence for one world revision."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

HELD_STATES = frozenset({"held_by_effector", "attached_to_effector"})


def verified_attachment_at(snapshot: Any, entity_id: str, robot_id: str, effector_id: str) -> dict[str, Any] | None:
    """Return lifecycle evidence when ES itself verified ``entity_id`` as held by this effector."""
    lifecycles = getattr(snapshot, "entity_lifecycles", None)
    if not isinstance(lifecycles, Mapping):
        return None
    return attachment_evidence(lifecycles.get(str(entity_id)), robot_id, effector_id)


def attachment_evidence(record: Any, robot_id: str, effector_id: str) -> dict[str, Any] | None:
    """Resolve a typed or serialized lifecycle record with the same owner checks."""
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


def verified_payload_ids(snapshot: Any, robot_id: str | None, effector_id: str | None) -> tuple[str, ...]:
    """Only a unique verified binding can select automatic payload geometry."""
    rid = robot_id or "default"
    eid = effector_id or "default"
    matches = tuple(
        entity for entity in snapshot.entity_lifecycles
        if verified_attachment_at(snapshot, entity, rid, eid) is not None
    )
    return matches if len(matches) == 1 else ()


def pending_payload(snapshot: Any, robot_id: str, effector_id: str) -> bool:
    """A conflicting or unverified declaration cannot authorize an empty sweep."""
    confirmed = verified_payload_ids(snapshot, robot_id, effector_id)
    robot = snapshot.robot_states.get(robot_id) or {}
    effector = (robot.get("effectors") or {}).get(effector_id) or {}
    declared = effector.get("held_entity_id")
    if declared and declared not in confirmed:
        return True
    for entity, record in snapshot.entity_lifecycles.items():
        if record.state not in HELD_STATES or record.effector_id != effector_id:
            continue
        owner = (record.metrics or {}).get("robot_id") or "default"
        if owner == robot_id and entity not in confirmed:
            return True
    return False
