"""Regression tests for the epistemic fail-closed invariants of EvidenceScene.

Every test here pins a hole that previously allowed a positive verdict
(``clear`` / ``verified`` / ``confidence == 1.0``) to be produced from absent or
uncorroborated evidence. They are grouped by the invariant they protect so a future
regression names the promise it broke.
"""

from __future__ import annotations

import numpy as np
import pytest

from evidencescene import (
    ContactCheck,
    IngestConfig,
    LifecycleUpdate,
    PlaneHint,
    RobotSpec,
    EffectorSpec,
    SweptPathQuery,
)
from evidencescene.protocol.errors import InvalidRequestError
from evidencescene.volumetric.clearance_primitives import (
    REASON_CONTAINS_UNOBSERVED_SPACE,
    REASON_INSUFFICIENT_OBSERVED_FREE,
    REASON_RATIO_MET_WITH_UNOBSERVED_POCKETS,
    REASON_VERIFIED_OBSERVED_FREE,
    summarize_swept_observability,
    swept_segment_observability_status,
)

from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd
from evidencescene.volumetric import Capsule3D


# ----------------------------------------------------------------------------------
# Invariant 1: an unobserved corridor is NEVER `clear`, under either unknown_policy.
# ----------------------------------------------------------------------------------


def test_zero_observed_corridor_is_unknown_under_both_policies():
    """A corridor with 0% observed-free coverage must be `unknown`, never `clear`.

    `allow_unknown_with_ratio` relaxes only the per-pose veto; it must never certify a
    corridor that was not observed at all. This was a real fail-open in
    `probe_clearance._summarize_branch`, which lacked the global coverage gate that
    `clearance_field` and `whole_arm_clearance` both had.
    """
    for policy in ("conservative", "allow_unknown_with_ratio"):
        decision, reason = summarize_swept_observability(
            blocked=False,
            observed_free_ratio=0.0,
            min_observed_free_ratio=0.85,
            unknown_policy=policy,
            has_unobserved_pose=True,
        )
        assert decision == "unknown", (policy, decision, reason)
        assert reason == REASON_INSUFFICIENT_OBSERVED_FREE, (policy, reason)


def test_ratio_policy_tolerates_pockets_only_above_threshold_and_says_so():
    """Above the ratio threshold `allow_unknown_with_ratio` may clear, but must not
    claim the corridor was fully observed."""
    decision, reason = summarize_swept_observability(
        blocked=False,
        observed_free_ratio=0.90,
        min_observed_free_ratio=0.85,
        unknown_policy="allow_unknown_with_ratio",
        has_unobserved_pose=True,
    )
    assert decision == "clear"
    assert reason == REASON_RATIO_MET_WITH_UNOBSERVED_POCKETS
    assert reason != REASON_VERIFIED_OBSERVED_FREE

    # The same corridor is refused under `conservative`.
    decision_c, reason_c = summarize_swept_observability(
        blocked=False,
        observed_free_ratio=0.90,
        min_observed_free_ratio=0.85,
        unknown_policy="conservative",
        has_unobserved_pose=True,
    )
    assert decision_c == "unknown"
    assert reason_c == REASON_CONTAINS_UNOBSERVED_SPACE


def test_fully_observed_corridor_is_clear_with_verified_reason():
    decision, reason = summarize_swept_observability(
        blocked=False,
        observed_free_ratio=1.0,
        min_observed_free_ratio=0.85,
        unknown_policy="conservative",
        has_unobserved_pose=False,
    )
    assert (decision, reason) == ("clear", REASON_VERIFIED_OBSERVED_FREE)


def test_measured_collision_dominates_unknown():
    """`blocked` must never be masked by insufficient evidence."""
    for policy in ("conservative", "allow_unknown_with_ratio"):
        decision, _ = summarize_swept_observability(
            blocked=True,
            observed_free_ratio=0.0,
            min_observed_free_ratio=0.85,
            unknown_policy=policy,
            has_unobserved_pose=True,
        )
        assert decision == "blocked", policy


def test_unknown_policy_is_validated():
    with pytest.raises(ValueError):
        summarize_swept_observability(
            blocked=False,
            observed_free_ratio=1.0,
            min_observed_free_ratio=0.85,
            unknown_policy="trust_me",
            has_unobserved_pose=False,
        )


def test_segment_status_is_policy_independent():
    """A segment's status is a factual claim about that segment, so it must not vary
    with the aggregation policy."""
    assert swept_segment_observability_status(
        blocked=False, observed_free_ratio=0.0, min_observed_free_ratio=0.85
    ) == "unknown"
    assert swept_segment_observability_status(
        blocked=False, observed_free_ratio=1.0, min_observed_free_ratio=0.85
    ) == "clear"
    assert swept_segment_observability_status(
        blocked=True, observed_free_ratio=1.0, min_observed_free_ratio=0.85
    ) == "blocked"


def test_unobserved_swept_corridor_via_public_sdk_is_not_clear():
    """End-to-end: sweep far outside every camera's field of view. The public receipt
    must not claim `clear`."""
    _svc, _client, scene = open_in_process_scene("epistemic_swept_unobserved")
    frame, _masks = render_box_scene_rgbd(
        camera_id="top",
        cam_pos=(0.0, 0.0, 0.8),
        target=(0.0, 0.0, 0.0),
        boxes=[{"id": "blk", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.05), "rgb": (200, 60, 40)}],
        camera_role="overhead",
    )
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene.writer.upsert_robot(
        RobotSpec(
            robot_id="arm0",
            effectors={
                "default": EffectorSpec(
                    tool_capsules_local=(
                        {"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.03], "radius_m": 0.018},
                    ),
                    max_jaw_width_m=0.08,
                    wrist_to_tcp_m=0.03,
                )
            },
        )
    )
    # Sweep 2 m to the side: entirely outside the single overhead camera's frustum.
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, 3] = [2.0, 0.0, 0.30]
    T1 = np.eye(4, dtype=np.float64)
    T1[:3, 3] = [2.0, 1.0, 0.30]
    for policy in ("conservative", "allow_unknown_with_ratio"):
        receipt = scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=(T0, T1),
                held_obb=None,
                unknown_policy=policy,
            )
        )
        assert receipt.status != "clear", (
            f"policy={policy} certified an unobserved corridor as clear: {receipt.status} / {receipt.reason}"
        )
        assert receipt.status in ("unknown", "blocked"), receipt.status


def test_unobserved_dual_hypothesis_probe_branch_is_not_clear():
    """Directly exercise the dual-hypothesis branch summarizer with a fully unobserved
    corridor.

    This evaluator runs a SEPARATE swept-clearance implementation from
    `clearance_field` / `whole_arm_clearance`. It previously lacked the global
    observed-free coverage gate under `allow_unknown_with_ratio`, so a 0%-observed
    corridor was certified `clear` with reason `swept_corridor_verified_observed_free`.
    """
    from evidencescene.volumetric.probe_clearance import _summarize_branch

    n_poses, n_q = 3, 4
    free_by_pose = np.zeros((n_poses, n_q), dtype=bool)  # NOTHING observed free
    probes_all = np.zeros((n_poses, n_q, 3), dtype=np.float64)
    alphas = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    seg_meta = [(0, 0, n_poses, alphas, 0.0, 0.10)]

    for policy in ("conservative", "allow_unknown_with_ratio"):
        out = _summarize_branch(
            name="carried",
            pose_min_clear=np.full(n_poses, 0.05, dtype=np.float64),
            pose_occ_hits=np.zeros(n_poses, dtype=np.int64),
            pose_contact_xyz=np.zeros((n_poses, 3), dtype=np.float64),
            pose_contact_valid=np.zeros(n_poses, dtype=bool),
            pose_block_reason=[None] * n_poses,
            free_by_pose=free_by_pose,
            probes_all=probes_all,
            seg_meta=seg_meta,
            total_length=0.10,
            unknown_policy=policy,
            min_observed_free_ratio=0.85,
            owner_of_point=lambda _p: None,
            active_views=(),
            active_robot_caps=(),
            ray_free_margin_m=0.012,
            voxel_size_m=0.005,
        )
        assert out["observed_free_ratio"] == 0.0, out
        assert out["decision"] != "clear", (
            f"policy={policy} certified a 0%-observed corridor as clear: {out['decision']} / {out['reason']}"
        )
        assert out["decision"] == "unknown", out
        assert out["reason"] != REASON_VERIFIED_OBSERVED_FREE, out["reason"]
        # Every segment must independently report `unknown`, never `clear`.
        assert all(seg.status == "unknown" for seg in out["segments"]), out["segments"]


def test_unobserved_dual_hypothesis_probe_via_public_sdk_is_not_clear():
    """End-to-end guard: proposing an unconfirmed payload must never yield `clear`
    for a corridor the retained views do not cover."""
    _svc, _client, scene = open_in_process_scene("epistemic_dual_hypothesis_unobserved")
    frame, _masks = render_box_scene_rgbd(
        camera_id="top",
        cam_pos=(0.0, 0.0, 0.8),
        target=(0.0, 0.0, 0.0),
        boxes=[{"id": "blk", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.05), "rgb": (200, 60, 40)}],
        camera_role="overhead",
    )
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene.writer.upsert_robot(
        RobotSpec(
            robot_id="arm0",
            effectors={
                "default": EffectorSpec(
                    tool_capsules_local=(
                        {"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.03], "radius_m": 0.018},
                    ),
                    max_jaw_width_m=0.08,
                    wrist_to_tcp_m=0.03,
                )
            },
        )
    )
    entity_ids = list(scene.queries.entities().entities.keys())
    assert entity_ids, "expected the ingested box to produce an entity"
    # Approach path entirely outside the overhead camera's frustum.
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, 3] = [2.0, 0.0, 0.30]
    T1 = np.eye(4, dtype=np.float64)
    T1[:3, 3] = [2.0, 1.0, 0.30]
    for policy in ("conservative", "allow_unknown_with_ratio"):
        receipt = scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=(T0, T1),
                held_obb=None,
                unknown_policy=policy,
                proposed_payload_entity_id=entity_ids[0],
            )
        )
        assert receipt.status != "clear", (
            f"dual-hypothesis probe certified an unobserved corridor as clear under "
            f"policy={policy}: {receipt.status} / {receipt.reason}"
        )
        assert receipt.reason != REASON_VERIFIED_OBSERVED_FREE, receipt.reason


# ----------------------------------------------------------------------------------
# Invariant 2: no evidence gate may be disabled by a caller-supplied threshold.
# ----------------------------------------------------------------------------------


def test_zero_evidence_threshold_is_rejected():
    """`min_observed_free_ratio=0.0` would switch the observed-free gate off entirely."""
    with pytest.raises(ValueError, match="min_observed_free_ratio"):
        SweptPathQuery(waypoints=(np.eye(4), np.eye(4)), held_obb=None, min_observed_free_ratio=0.0)


def test_negative_and_overshoot_evidence_thresholds_are_rejected():
    with pytest.raises(ValueError):
        SweptPathQuery(waypoints=(np.eye(4), np.eye(4)), held_obb=None, min_observed_free_ratio=-0.1)
    with pytest.raises(ValueError):
        SweptPathQuery(waypoints=(np.eye(4), np.eye(4)), held_obb=None, min_observed_free_ratio=1.5)


def test_default_evidence_threshold_is_conservative():
    q = SweptPathQuery(waypoints=(np.eye(4), np.eye(4)), held_obb=None)
    assert q.min_observed_free_ratio == 0.85
    assert q.unknown_policy == "conservative"


# ----------------------------------------------------------------------------------
# Invariant 3: `confidence` is never synthesized from a boolean outcome.
# ----------------------------------------------------------------------------------


def test_verification_confidence_is_not_fabricated():
    """No evaluator emits a calibrated confidence, so the receipt must report `None`
    rather than a synthetic 1.0/0.0 derived from `passed`."""
    from evidencescene.protocol.receipts import VerificationReceipt

    r = VerificationReceipt(cursor=_cursor(), kind="containment", passed=True)
    assert r.confidence is None
    assert r.to_dict()["confidence"] is None
    assert VerificationReceipt.from_dict(r.to_dict()).confidence is None


def test_verification_confidence_roundtrips_when_genuinely_supplied():
    from evidencescene.protocol.receipts import VerificationReceipt

    r = VerificationReceipt(cursor=_cursor(), kind="containment", passed=True, confidence=0.62)
    assert r.to_dict()["confidence"] == 0.62
    assert VerificationReceipt.from_dict(r.to_dict()).confidence == 0.62


def test_contact_passed_requires_an_expectation():
    """`expected_surface_contact` and `consistent_free_motion` are opposite physical
    outcomes; `passed` must be judged against the caller's stated expectation."""
    c_contact = ContactCheck(contact={"contact_point_xyz_m": [0.0, 0.0, 0.0]}, expect_contact=True)
    c_free = ContactCheck(contact={"contact_point_xyz_m": [0.0, 0.0, 0.0]}, expect_contact=False)
    assert c_contact.expect_contact is True
    assert c_free.expect_contact is False
    # The expectation must survive the wire.
    assert ContactCheck.from_payload(c_contact.to_payload()).expect_contact is True
    assert ContactCheck.from_payload(c_free.to_payload()).expect_contact is False


# ----------------------------------------------------------------------------------
# Invariant 4: a caller may not assert a `verified` lifecycle without evidence.
# ----------------------------------------------------------------------------------


def test_lifecycle_update_defaults_are_not_verified():
    """A lifecycle publication must never default to a verified state."""
    upd = LifecycleUpdate(world_xyz_m=(0.1, 0.2, 0.3))
    assert upd.state == "unknown"
    assert upd.fov_status == "unknown"
    assert LifecycleUpdate.from_payload(upd.to_payload()).state == "unknown"
    assert LifecycleUpdate.from_payload(upd.to_payload()).fov_status == "unknown"


def test_verified_lifecycle_without_evidence_is_rejected():
    """A verified claim that no retained view corroborates must be refused outright --
    otherwise region containment would consume it as observational evidence."""
    _svc, _client, scene = open_in_process_scene("epistemic_lifecycle_no_evidence")
    with pytest.raises(InvalidRequestError):
        scene.writer.update_entity(
            "ghost",
            LifecycleUpdate(world_xyz_m=(0.30, 0.00, 0.04), state="relocated_verified", fov_status="in_fov"),
        )


def test_verified_lifecycle_requires_a_position():
    _svc, _client, scene = open_in_process_scene("epistemic_lifecycle_no_xyz")
    with pytest.raises(InvalidRequestError):
        scene.writer.update_entity(
            "ghost",
            LifecycleUpdate(state="in_fov_verified", fov_status="in_fov"),
        )


def test_verified_lifecycle_rejects_contradictory_fov_status():
    _svc, _client, scene = open_in_process_scene("epistemic_lifecycle_fov_conflict")
    with pytest.raises(InvalidRequestError):
        scene.writer.update_entity(
            "ghost",
            LifecycleUpdate(world_xyz_m=(0.30, 0.00, 0.04), state="in_fov_verified", fov_status="occluded"),
        )


def test_non_verified_lifecycle_is_always_accepted():
    """The gate must not block honest non-verified publications."""
    _svc, _client, scene = open_in_process_scene("epistemic_lifecycle_unverified_ok")
    receipt = scene.writer.update_entity(
        "ghost",
        LifecycleUpdate(world_xyz_m=(0.30, 0.00, 0.04), state="remembered_out_of_fov", fov_status="out_of_fov"),
    )
    assert receipt.status == "ok"


def test_verified_lifecycle_is_accepted_when_genuinely_observed():
    """The gate must not be over-strict: a position that a retained view actually
    measures as a surface is corroborated and accepted."""
    _svc, _client, scene = open_in_process_scene("epistemic_lifecycle_observed")
    frame, _masks = render_box_scene_rgbd(
        camera_id="top",
        cam_pos=(0.0, 0.0, 0.8),
        target=(0.0, 0.0, 0.0),
        boxes=[{"id": "blk", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.05), "rgb": (200, 60, 40)}],
        camera_role="overhead",
    )
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    # Top face of the box at z = 0.05, directly under the overhead camera.
    receipt = scene.writer.update_entity(
        "blk",
        LifecycleUpdate(
            world_xyz_m=(0.0, 0.0, 0.05),
            state="in_fov_verified",
            fov_status="in_fov",
            observing_camera_id="top",
        ),
    )
    assert receipt.status == "ok"


def _cursor():
    from evidencescene import SceneCursor

    return SceneCursor("epistemic", 1, 1)
