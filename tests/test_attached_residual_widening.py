"""Tests for the rigidly-attached residual widening of the contact envelope.

A candidate certified for entity X excludes only X's own measured surface voxels. When
perception fragments an object so an unlabelled residual holds most of the surface, no
grasp can be certified: the residual is not addressable by a policy (entity ids are
scene-local sequence numbers) and the envelope refuses to cover it.

The widening is deliberately narrow and every decision is disclosed. The criteria were
calibrated against 476 (parent, residual) contained_in pairs across 23 real scenes, where
no evidence of a separate object flush inside a labelled entity was found, and where the
residual owned MORE voxels than its labelled parent in 304 of 476 pairs.

Three boundary cases observed in that data are covered explicitly:
  - multi-parent residuals (8 cases) must fail closed, not widen for both parents
  - the absolute 2 cm gap threshold was too tight for large fragments
  - negative vertical_gap_m (42 pairs, min -0.03167) means interpenetration, which is
    strong attachment evidence rather than a problem
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from evidencescene.volumetric.terminal_contact_clearance import (
    MAX_ATTACHED_GAP_M,
    MIN_ATTACHED_OVERLAP_XY,
    resolve_attached_residual_ids,
)


def _state(*, residual: bool, label: str | None, z_min: float = 0.90, z_max: float = 1.00):
    return SimpleNamespace(
        is_residual=residual,
        concept_label=label,
        height=SimpleNamespace(z_min_m=z_min, z_max_m=z_max),
        voxel_count=100,
    )


def _edge(subject: str, obj: str, *, overlap: float = 0.98, gap: float = 0.005,
          relation: str = "contained_in", observability: str = "verified"):
    return SimpleNamespace(
        subject_id=subject,
        object_id=obj,
        relation=relation,
        confidence=0.98,
        overlap_xy_ratio=overlap,
        vertical_gap_m=gap,
        observability=observability,
    )


def test_flush_unlabelled_residual_is_attached() -> None:
    states = {
        "carafe": _state(residual=False, label="glass coffee carafe"),
        "res_0024": _state(residual=True, label=None),
    }
    edges = [_edge("res_0024", "carafe")]
    attached, rejected = resolve_attached_residual_ids("carafe", edges, states)
    assert attached == ("res_0024",)
    assert rejected == ()


def test_labelled_child_is_never_widened() -> None:
    """A separately labelled object inside a container stays an obstacle."""
    states = {
        "bowl": _state(residual=False, label="bowl"),
        "mug": _state(residual=False, label="mug"),
    }
    edges = [_edge("mug", "bowl")]
    attached, rejected = resolve_attached_residual_ids("bowl", edges, states)
    assert attached == ()
    assert rejected == ()


def test_multi_parent_residual_fails_closed() -> None:
    """A residual claimed by two labelled parents is ambiguous: do not widen for either."""
    states = {
        "coffee": _state(residual=False, label="coffee"),
        "carafe": _state(residual=False, label="glass coffee carafe"),
        "obj_6": _state(residual=True, label=None),
    }
    edges = [_edge("obj_6", "coffee", overlap=0.77, gap=0.0016),
             _edge("obj_6", "carafe", overlap=0.77, gap=0.0016)]
    attached, rejected = resolve_attached_residual_ids("carafe", edges, states)
    assert attached == (), "ambiguous multi-parent residual must not be widened"
    reasons = {r["reason"] for r in rejected}
    assert "ambiguous_parent" in reasons
    assert any(r.get("candidate_parents") for r in rejected), "the ambiguity must be disclosed"


def test_negative_gap_interpenetration_is_attachment_evidence() -> None:
    """A negative vertical gap means the residual extends below the parent floor."""
    states = {
        "carafe": _state(residual=False, label="glass coffee carafe"),
        "res_1": _state(residual=True, label=None),
    }
    edges = [_edge("res_1", "carafe", gap=-0.03167)]
    attached, _ = resolve_attached_residual_ids("carafe", edges, states)
    assert attached == ("res_1",), "interpenetration is strong attachment evidence"


def test_large_fragment_beyond_absolute_gap_but_vertically_co_extensive() -> None:
    """A fragment 3.7 cm off with 1.0 overlap and a large voxel count must still attach.

    The absolute 2 cm threshold alone was too tight for this observed case; the relative
    vertical-overlap criterion is what admits it.
    """
    states = {
        "carafe": _state(residual=False, label="glass coffee carafe", z_min=0.914, z_max=1.014),
        "res_0025": _state(residual=True, label=None, z_min=0.900, z_max=1.020),
    }
    edges = [_edge("res_0025", "carafe", overlap=1.0, gap=0.037)]
    attached, rejected = resolve_attached_residual_ids("carafe", edges, states)
    assert attached == ("res_0025",), f"rejected: {rejected}"


def test_low_xy_overlap_is_rejected() -> None:
    states = {
        "carafe": _state(residual=False, label="glass coffee carafe"),
        "res_1": _state(residual=True, label=None),
    }
    edges = [_edge("res_1", "carafe", overlap=MIN_ATTACHED_OVERLAP_XY - 0.1)]
    attached, rejected = resolve_attached_residual_ids("carafe", edges, states)
    assert attached == ()
    assert any(r["reason"] == "insufficient_xy_overlap" for r in rejected)


def test_unverified_edge_fails_closed() -> None:
    states = {
        "carafe": _state(residual=False, label="glass coffee carafe"),
        "res_1": _state(residual=True, label=None),
    }
    edges = [_edge("res_1", "carafe", observability="unknown")]
    attached, rejected = resolve_attached_residual_ids("carafe", edges, states)
    assert attached == ()
    assert any(r["reason"] == "edge_not_verified" for r in rejected)


def test_separated_residual_is_rejected() -> None:
    """A residual far above the parent with no vertical overlap must not attach."""
    states = {
        "carafe": _state(residual=False, label="glass coffee carafe", z_min=0.90, z_max=0.95),
        "res_1": _state(residual=True, label=None, z_min=1.20, z_max=1.30),
    }
    edges = [_edge("res_1", "carafe", gap=0.25)]
    attached, rejected = resolve_attached_residual_ids("carafe", edges, states)
    assert attached == ()
    assert any(r["reason"] == "not_vertically_co_extensive" for r in rejected)


def test_no_edges_or_no_states_is_empty() -> None:
    assert resolve_attached_residual_ids("x", None, {"x": _state(residual=False, label="x")}) == ((), ())
    assert resolve_attached_residual_ids("x", [], None) == ((), ())


def test_other_relation_types_are_ignored() -> None:
    states = {
        "carafe": _state(residual=False, label="glass coffee carafe"),
        "res_1": _state(residual=True, label=None),
    }
    for rel in ("supported_by", "adjacent_contact", "part_of"):
        attached, _ = resolve_attached_residual_ids("carafe", [_edge("res_1", "carafe", relation=rel)], states)
        assert attached == (), f"relation {rel!r} must not widen the envelope"


# ----------------------------------------------------------------------------------
# Ownership input must be the EXPLICIT attached ids, never "every non-target key".
# ----------------------------------------------------------------------------------


def _owned_mask(entity_voxel_keys, attached_entity_ids, occ_keys=(11, 22)):
    import numpy as np

    from evidencescene.volumetric.terminal_contact_clearance import (
        resolve_target_owned_voxels_and_points,
    )

    occ = np.asarray(occ_keys, dtype=np.int64)
    mask, _pts, _unq = resolve_target_owned_voxels_and_points(
        entity_id="target",
        occ_keys_raw=occ,
        occ_xyz=np.zeros((len(occ), 3)),
        in_ex_base=np.zeros(len(occ), dtype=bool),
        entity_voxel_keys=entity_voxel_keys,
        entity_surface_pts=None,
        cand_record={},
        voxel_size_m=0.01,
        attached_entity_ids=attached_entity_ids,
    )
    return mask.tolist()


def test_unrelated_entity_keys_are_not_treated_as_attached() -> None:
    """Regression: every non-target key was unioned into the ownership mask.

    With target:[11] and other:[22] the helper returned [True, True], marking an unrelated
    entity's voxels as target-owned and therefore excluded from collision checking. Only
    the explicitly attached ids may widen ownership.
    """
    keys = {"target": [11], "other": [22]}
    assert _owned_mask({k: __import__("numpy").asarray(v) for k, v in keys.items()}, ()) == [
        True,
        False,
    ]


def test_explicit_attachment_widens_ownership() -> None:
    import numpy as np

    keys = {"target": np.asarray([11]), "other": np.asarray([22])}
    assert _owned_mask(keys, ("other",)) == [True, True]


def test_attaching_one_entity_does_not_widen_to_a_third() -> None:
    """A third, unattached entity must stay an obstacle when another id is attached."""
    import numpy as np

    keys = {
        "target": np.asarray([11]),
        "attached": np.asarray([22]),
        "bystander": np.asarray([33]),
    }
    assert _owned_mask(keys, ("attached",), occ_keys=(11, 22, 33)) == [True, True, False]


def test_resolver_reads_mapping_edges_as_snapshots_store_them() -> None:
    """A snapshot stores relation edges as mappings, not objects.

    Regression: the resolver used attribute access only, so `getattr(edge, "relation", "")`
    returned "" for every mapping edge and the attachment resolver was a no-op in
    production. The widening, its ownership mask and its downgrade were all inert.
    """
    from types import MappingProxyType, SimpleNamespace

    def _st(residual, label, z0, z1):
        return SimpleNamespace(
            is_residual=residual,
            concept_label=label,
            height=SimpleNamespace(z_min_m=z0, z_max_m=z1),
            voxel_count=100,
        )

    states = {"bowl": _st(False, "bowl", 0.90, 1.00), "res_1": _st(True, None, 0.91, 0.99)}
    payload = {
        "subject_id": "res_1",
        "object_id": "bowl",
        "relation": "contained_in",
        "confidence": 0.98,
        "overlap_xy_ratio": 0.98,
        "vertical_gap_m": 0.004,
        "observability": "verified",
    }
    as_mapping = resolve_attached_residual_ids("bowl", [MappingProxyType(payload)], states)
    as_object = resolve_attached_residual_ids(
        "bowl", [SimpleNamespace(**payload)], states
    )
    assert as_mapping[0] == ("res_1",), f"mapping edge not read: {as_mapping}"
    assert as_object[0] == ("res_1",), f"object edge not read: {as_object}"
