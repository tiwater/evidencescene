"""Client-side ``Snapshot`` read handle and receipt reconstruction.

Split out of :mod:`evidencescene.client.scene_client` so the claim surface keeps its own
module boundary. The handle is pinned to one cursor at acquisition: every claim and
enumeration issued through it answers about the same world state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields
from typing import Any

from evidencescene.protocol.claims import (
    Claim, ClaimReceipt, CompleteMatches, MatchReceipt, PartialMatches, Pattern, QueryScope, decode_wire, encode_wire,
)
from evidencescene.protocol.errors import InvalidRequestError, ServiceTransportError
from evidencescene.protocol.receipts import SnapshotReceipt
from evidencescene.protocol.types import SceneCursor


def _scope_from_wire(raw: Any) -> QueryScope:
    if not isinstance(raw, Mapping):
        raise InvalidRequestError("receipt is missing its scope")
    return QueryScope(
        predicate=str(raw.get("predicate") or ""),
        bound_roles=dict(raw.get("bound_roles") or {}),
        open_role=raw.get("open_role"),
        open_role_type=raw.get("open_role_type"),
        search_domain=str(raw.get("search_domain") or ""),
    )


def _cursor_from_wire(raw: Any) -> SceneCursor:
    if not isinstance(raw, Mapping):
        raise InvalidRequestError("receipt is missing its cursor")
    return SceneCursor(str(raw["scene_id"]), int(raw["epoch"]), int(raw["revision"]))


def _claim_receipt_from_wire(raw: Any) -> ClaimReceipt:
    """Rebuild a typed :class:`ClaimReceipt` from the transport mapping."""

    if not isinstance(raw, Mapping):
        raise InvalidRequestError("evaluate returned a non-mapping receipt")
    return ClaimReceipt(
        cursor=_cursor_from_wire(raw.get("cursor")),
        scope=_scope_from_wire(raw.get("scope")),
        status=str(raw.get("status") or "unknown"),
        claim=dict(decode_wire(raw.get("claim") or {})),
        reason=str(raw.get("reason") or ""),
        evidence=tuple(decode_wire(e) for e in (raw.get("evidence") or ())),
        reobservation_hint=decode_wire(raw["reobservation_hint"]) if raw.get("reobservation_hint") else None,
    )


def _match_receipt_from_wire(raw: Any) -> MatchReceipt:
    """Rebuild the :class:`CompleteMatches` | :class:`PartialMatches` tagged union."""

    if not isinstance(raw, Mapping):
        raise InvalidRequestError("find returned a non-mapping receipt")
    kind = str(raw.get("kind") or "")
    cursor = _cursor_from_wire(raw.get("cursor"))
    scope = _scope_from_wire(raw.get("scope"))
    evidence = tuple(decode_wire(e) for e in (raw.get("evidence") or ()))
    if kind == "complete":
        if not isinstance(raw.get("matches"), list) or "known_matches" in raw or "partial_reason" in raw:
            raise ServiceTransportError("Malformed complete match receipt")
        return CompleteMatches(
            cursor=cursor,
            scope=scope,
            matches=tuple(decode_wire(m) for m in (raw.get("matches") or ())),
            evidence=evidence,
        )
    if kind == "partial":
        if not isinstance(raw.get("known_matches"), list) or "matches" in raw:
            raise ServiceTransportError("Malformed partial match receipt")
        return PartialMatches(
            cursor=cursor,
            scope=scope,
            partial_reason=str(raw.get("partial_reason") or ""),
            known_matches=tuple(decode_wire(m) for m in (raw.get("known_matches") or ())),
            evidence=evidence,
        )
    raise InvalidRequestError(f"find returned an untagged receipt: kind={kind!r}")


class Snapshot(SnapshotReceipt):
    """The cursor-pinned snapshot: the read receipt, and the handle that answers claims.

    ``Scene.snapshot`` returns this, so the documented entry stays the only one and every
    existing ``isinstance(..., SnapshotReceipt)`` check keeps passing. Receipt fields are
    the object's own fields; ``evaluate`` and ``find`` answer about the same pinned world
    state. Acquiring a handle never re-reads the head.
    """

    def __init__(self, query: Callable[[str, Mapping[str, Any]], Any], receipt: SnapshotReceipt) -> None:
        super().__init__(**{f.name: getattr(receipt, f.name) for f in fields(SnapshotReceipt)})
        object.__setattr__(self, "_query", query)

    def __repr__(self) -> str:
        return f"Snapshot(cursor={self.cursor!r})"

    @property
    def scene_id(self) -> str:
        """The scene this snapshot belongs to."""
        return self.cursor.scene_id

    def evaluate(self, claim: Claim) -> ClaimReceipt:
        """Evaluate a closed proposition about this world.

        Returns a :class:`ClaimReceipt` whose ``status`` is ``supported``, ``refuted`` or
        ``unknown``. ``unknown`` is never a pass: branch on ``is_supported`` /
        ``is_refuted`` / ``is_unknown`` rather than on a string comparison.
        """
        raw = self._query(
            "evaluate",
            {"at_cursor": self.cursor.to_dict(), "claim": encode_wire(claim)},
        )
        receipt = _claim_receipt_from_wire(raw)
        if receipt.cursor != self.cursor:
            raise ServiceTransportError("Service answered at a different snapshot cursor")
        return receipt

    def find(self, pattern: Pattern) -> MatchReceipt:
        """Enumerate the supported values for one open role of ``pattern``.

        Returns the tagged union :class:`CompleteMatches` | :class:`PartialMatches`. A
        partial result permits additional or unidentified members; it never silently
        narrows the requested domain to the visible region.
        """
        raw = self._query(
            "find",
            {"at_cursor": self.cursor.to_dict(), "pattern": encode_wire(pattern)},
        )
        receipt = _match_receipt_from_wire(raw)
        if receipt.cursor != self.cursor:
            raise ServiceTransportError("Service answered at a different snapshot cursor")
        return receipt
