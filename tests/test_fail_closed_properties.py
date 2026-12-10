"""Property tests for the fail-closed invariant.

The project's core promise is that unobserved, occluded, masked, out-of-FOV or evicted
space yields ``unknown`` (with an actionable reobservation hint) or ``RevisionConflict``
-- never a fabricated positive verdict. Three real defects of exactly this shape were
found and fixed (a 0%-observed swept corridor certified ``clear``; a verification
``confidence`` synthesized from a boolean; a caller-asserted ``verified`` entity
lifecycle), and each had zero test coverage when it was found.

These tests assert the invariant as a PROPERTY over evidence-starved scenes rather than
as individual regressions, so a future change of the same shape fails here.

Each test builds a scene whose evidence is deliberately absent in one specific way and
asserts that no positive verdict appears.
"""

from __future__ import annotations

import numpy as np
import pytest

from evidencescene import (
    ContactProposalParams,
    EffectorSpec,
    IngestConfig,
    LifecycleUpdate,
    PlaneHint,
    RobotSpec,
    SweptPathQuery,
)
from evidencescene.protocol.errors import InvalidRequestError
from evidencescene.volumetric.clearance_primitives import (
    summarize_swept_observability,
    swept_segment_observability_status,
)

from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd


POSITIVE_STATUSES = frozenset(
    {"clear", "verified", "yes", "ready", "stable", "stationary", "observed_free", "ok"}
)


def _robot() -> RobotSpec:
    return RobotSpec(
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


def _ingest(scene, frame) -> None:
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )


def _box_frame():
    return render_box_scene_rgbd(
        camera_id="top",
        cam_pos=(0.0, 0.0, 0.8),
        target=(0.0, 0.0, 0.0),
        boxes=[{"id": "blk", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.05), "rgb": (200, 60, 40)}],
        camera_role="overhead",
    )


# ----------------------------------------------------------------------------------
# Swept clearance: no corridor may be certified from absent coverage.
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize("observed_ratio", [0.0, 0.1, 0.3, 0.5, 0.84])
@pytest.mark.parametrize("policy", ["conservative", "allow_unknown_with_ratio"])
def test_swept_observability_never_clears_below_threshold(observed_ratio: float, policy: str) -> None:
    """Any coverage below the threshold must be `unknown`, under BOTH policies.

    `allow_unknown_with_ratio` relaxes only the per-pose veto; it must never certify a
    corridor whose global observed-free coverage is short. This is the exact defect that
    was live in `probe_clearance._summarize_branch`.
    """
    decision, reason = summarize_swept_observability(
        blocked=False,
        observed_free_ratio=observed_ratio,
        min_observed_free_ratio=0.85,
        unknown_policy=policy,
        has_unobserved_pose=True,
    )
    assert decision != "clear", (observed_ratio, policy, decision, reason)
    assert decision == "unknown"


@pytest.mark.parametrize("observed_ratio", [0.0, 0.5, 0.849])
def test_swept_segment_status_is_never_clear_when_under_observed(observed_ratio: float) -> None:
    """A segment's status is a factual claim about that segment, independent of policy."""
    assert (
        swept_segment_observability_status(
            blocked=False, observed_free_ratio=observed_ratio, min_observed_free_ratio=0.85
        )
        == "unknown"
    )


def test_swept_corridor_outside_every_frustum_is_never_clear() -> None:
    """End-to-end: a corridor no camera can see must not be certified."""
    _svc, _client, scene = open_in_process_scene("failclosed_out_of_fov")
    frame, _ = _box_frame()
    _ingest(scene, frame)
    scene.writer.upsert_robot(_robot())
    T0 = np.eye(4)
    T0[:3, 3] = [2.0, 0.0, 0.30]
    T1 = np.eye(4)
    T1[:3, 3] = [2.0, 1.0, 0.30]
    for policy in ("conservative", "allow_unknown_with_ratio"):
        r = scene.queries.check_clearance(
            SweptPathQuery(waypoints=(T0, T1), held_obb=None, unknown_policy=policy)
        )
        assert r.status != "clear", f"policy={policy} certified an unseen corridor: {r.status}/{r.reason}"
        assert r.status in ("unknown", "blocked")


# ----------------------------------------------------------------------------------
# Evidence thresholds may not be disabled by the caller.
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan")])
def test_evidence_threshold_cannot_be_zeroed(bad: float) -> None:
    """A zero coverage threshold would switch the observed-free gate off entirely."""
    with pytest.raises(ValueError):
        SweptPathQuery(waypoints=(np.eye(4), np.eye(4)), held_obb=None, min_observed_free_ratio=bad)


# ----------------------------------------------------------------------------------
# Lifecycle: a caller may not assert verification without evidence.
# ----------------------------------------------------------------------------------


def test_verified_lifecycle_is_refused_without_corroborating_views() -> None:
    _svc, _client, scene = open_in_process_scene("failclosed_lifecycle_no_views")
    with pytest.raises(InvalidRequestError):
        scene.writer.update_entity(
            "ghost",
            LifecycleUpdate(
                world_xyz_m=(0.30, 0.00, 0.04), state="relocated_verified", fov_status="in_fov"
            ),
        )


def test_lifecycle_defaults_are_never_verified() -> None:
    upd = LifecycleUpdate(world_xyz_m=(0.1, 0.2, 0.3))
    assert upd.state == "unknown"
    assert upd.fov_status == "unknown"
    assert upd.state not in POSITIVE_STATUSES
    assert upd.fov_status not in POSITIVE_STATUSES


# ----------------------------------------------------------------------------------
# Confidence: no magnitude may be synthesized from a boolean outcome.
# ----------------------------------------------------------------------------------


def test_verification_confidence_is_absent_not_synthesized() -> None:
    """A boolean `passed` carries no evidential magnitude, so confidence must be None."""
    from evidencescene.protocol.receipts import VerificationReceipt
    from evidencescene import SceneCursor

    for passed in (True, False):
        r = VerificationReceipt(cursor=SceneCursor("s", 0, 1), kind="containment", passed=passed)
        assert r.confidence is None, f"passed={passed} produced confidence={r.confidence}"


# ----------------------------------------------------------------------------------
# Affordance: a proposal set may not be `ready` while asserting nothing.
# ----------------------------------------------------------------------------------


def test_propose_contacts_on_empty_scene_is_not_ready() -> None:
    """No entity, no observation -- the receipt must not claim readiness."""
    _svc, _client, scene = open_in_process_scene("failclosed_empty_scene")
    scene.writer.upsert_robot(_robot())
    r = scene.queries.propose_contacts("nonexistent_entity", ContactProposalParams())
    assert r.status != "ready", r
    assert not r.candidates, r.candidates


@pytest.mark.xfail(
    strict=True,
    reason=(
        "KNOWN GAP: with no robot registered and no gripper_override, the dispatch falls back "
        "to a default GripperSpec() and still returns status='ready' with "
        "reason='grasp_body_affordance_certified'. The receipt carries no disclosure that the "
        "gripper geometry was assumed, so a positive 'certified' claim is made from invented "
        "geometry. Either refuse, or disclose the assumed gripper in metrics/reason."
    ),
)
def test_propose_contacts_with_no_robot_registered_discloses_the_assumed_gripper() -> None:
    """A proposal certified against an INVENTED gripper must say so, or refuse."""
    _svc, _client, scene = open_in_process_scene("failclosed_no_robot")
    frame, _ = _box_frame()
    _ingest(scene, frame)
    entity_ids = list(scene.queries.entities().entities.keys())
    assert entity_ids
    r = scene.queries.propose_contacts(entity_ids[0], ContactProposalParams())
    d = r.to_dict()
    discloses = any(
        "grip" in str(k).lower() or "assum" in str(k).lower() or "default" in str(k).lower()
        for k in {**d.get("metrics", {}), "reason": d.get("reason", "")}
    )
    assert r.status != "ready" or discloses, (
        f"status={r.status!r} reason={d.get('reason')!r} with no disclosure that the gripper "
        "geometry was assumed rather than measured"
    )
