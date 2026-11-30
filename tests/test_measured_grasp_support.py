import numpy as np
import pytest

from evidencescene.tracking._grasp_support import GraspSupport


def test_only_observed_co_motion_establishes_an_attachment():
    tracker = GraspSupport.__new__(GraspSupport)
    tracker.geometry = np.array([0., 0., 1., 1.]), .04, "initial"
    tracker.anchor = None
    tracker.references = []
    rng = np.random.default_rng(1)
    hand = rng.uniform(-.04, .04, (21, 3)) + [0., 0., 1.]
    surface = rng.uniform(-.02, .02, (80, 3)) + [0., 0., 1.]
    pose = np.eye(4)
    tracker._observe(hand, "Right", pose, surface, "first")
    tracker._observe(hand, "Right", pose, surface, "still")
    assert tracker.anchor is None
    shifted = pose.copy()
    shifted[0, 3] = .06
    tracker._observe(hand, "Right", shifted, surface + [0.06, 0., 0.], "object-alone")
    assert tracker.anchor is None
    tracker._observe(hand + [.06, 0., 0.], "Right", shifted, surface + [.06, 0., 0.], "together")
    assert tracker.anchor[4:] == ("together", "first")


def test_corrupt_model_rejected_before_detector_initialization(tmp_path):
    weights = tmp_path / "hand.task"
    weights.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="pinned model"):
        GraspSupport(weights)


def test_surface_visibility_distinguishes_background_and_occluder():
    from types import SimpleNamespace
    from evidencescene.tracking._grasp_surface import ray_agreement

    frame = SimpleNamespace(intrinsics=np.eye(3), depth_mm=np.array([[1000, 1300, 800, 0, 1000]]),
                            mask=np.array([[1, 0, 0, 0, 0]]))
    points = np.column_stack((np.arange(5), np.zeros(5), np.ones(5)))
    # A second sample in the same ray is hidden behind the first.
    points = np.vstack((points, [0, 0, 1.4]))
    assert ray_agreement(points, np.eye(4), frame) == (1, 2, 4)


def test_submap_requires_a_later_grasp_and_retires_on_contradiction():
    from types import SimpleNamespace
    from evidencescene.tracking._grasp_submap import GraspSubmap

    state = GraspSubmap.__new__(GraspSubmap)
    state.gauge = state.confirmation = state.first_index = None
    state.tracker = SimpleNamespace(track_registered=lambda f: {"camera_from_object": np.eye(4)},
                                    _awaits_measured_link=False, close=lambda: None)
    frame = SimpleNamespace(evidence_hash="seed")
    seed = (np.eye(4), [0, 0, .8], {})
    assert state.update(frame, 1, seed) is None
    frame.evidence_hash = "second"
    assert state.update(frame, 2, seed) is None
    assert state.update(frame, 3, None) is None
    pose, evidence = state.update(frame, 4, seed)
    assert np.array_equal(pose, np.eye(4))
    assert evidence["seed"]["frame_hash"] == "seed"
    assert evidence["confirmation"]["frame_hash"] == "second"
    disagree = np.eye(4)
    disagree[0, 3] = .1
    assert state.update(frame, 5, (disagree, seed[1], {})) is None
    assert state.closed


def test_surface_distance_score_includes_both_observed_views():
    from evidencescene.tracking._grasp_shape_consensus import surface_scores

    source = np.array([[0., 0., 1.], [.02, 0., 1.]])
    target = np.vstack((source, [.1, 0., 1.], [.2, 0., 1.]))
    nearby = np.eye(4)
    far = np.eye(4)
    far[1, 3] = .5
    scores = surface_scores(np, source, target, np.stack([nearby, far]), .01)
    assert scores[0] == pytest.approx(2 / 3, abs=1e-3)
    assert scores[1] == 0


def test_gaps_in_observed_contact_retire_grasp_shape_anchors():
    from evidencescene.tracking._grasp_shape_consensus import GraspShapeConsensus

    state = GraspShapeConsensus()
    state.source = np.zeros((12, 3))
    state.last_contact = 4
    state.references.append(("old", None, None))
    assert state.update(None, 9, None, None, True) is None
    assert state.references == []


def test_grasp_material_checks_do_not_create_recursive_anchors(monkeypatch):
    from types import SimpleNamespace
    from evidencescene.tracking import _bidirectional_surface
    from evidencescene.tracking._grasp_shape_consensus import GraspShapeConsensus

    state = GraspShapeConsensus()
    state.center = np.array([0., 0., 1.])
    frame = lambda n: SimpleNamespace(evidence_hash=str(n))
    source = (np.eye(4), {"method": "independent"})
    for i in (0, 3, 6, 9):
        state.verify_material_motion(frame(i), i, source)
    assert [a.index for a in state.material_anchors] == [3, 6, 9]
    checks = {"forward": {"checked_cells": 8}, "reverse": {"checked_cells": 8}}
    prepared = []

    def prepare(frame):
        prepared.append(frame.evidence_hash)
        return SimpleNamespace(count=36, evidence_hash=frame.evidence_hash)

    monkeypatch.setattr(_bidirectional_surface, "TargetSurface", prepare)
    monkeypatch.setattr(_bidirectional_surface, "link_surfaces", lambda a, b: (np.eye(4), checks))
    pose, evidence = state.verify_material_motion(frame(10), 10, None)
    assert np.array_equal(pose, np.eye(4)) and evidence["source"] == source[1]
    assert [a.index for a in state.material_anchors] == [3, 6, 9]

    def contradictory(a, b):
        t = np.eye(4)
        if a.evidence_hash == "3":
            t[0, 3] = .20
        return t, checks

    monkeypatch.setattr(_bidirectional_surface, "link_surfaces", contradictory)
    assert state.verify_material_motion(frame(11), 11, None) is None
    assert prepared == ["10", "9", "6", "3", "11"]
    assert all(a.frame is None for a in state.material_anchors)


def test_last_independent_grasp_can_verify_a_gap_and_is_released_on_reset(monkeypatch):
    from types import SimpleNamespace
    from evidencescene.tracking import _bidirectional_surface
    from evidencescene.tracking._grasp_shape_consensus import GraspShapeConsensus

    state = GraspShapeConsensus()
    state.center = np.array([0., 0., 1.])
    frame = lambda i: SimpleNamespace(evidence_hash=str(i), count=40)
    monkeypatch.setattr(_bidirectional_surface, "TargetSurface", lambda f: f)
    correspondence = {"forward": {"checked_cells": 7}, "reverse": {"checked_cells": 8}}

    def link(source, target, **options):
        if source.evidence_hash == "1":
            return np.eye(4), correspondence
        return None

    monkeypatch.setattr(_bidirectional_surface, "link_surfaces", link)
    for i in (0, 1):
        state.verify_material_motion(frame(i), i, (np.eye(4), {"evidence_hash": str(i)}))
    pose, record = state.verify_material_motion(frame(2), 2, None)
    assert np.array_equal(pose, np.eye(4))
    assert record["source"] == {"evidence_hash": "1"}
    assert state.latest_material_anchor.index == 1
    state.clear_material_anchors()
    assert state.latest_material_anchor is None
    assert state.verify_material_motion(frame(3), 3, None) is None


def test_attached_contact_can_falsify_a_primary_pose_on_two_sets_of_range_cells():
    from evidencescene.tracking._grasp_support import checked_contact_pose, TIPS

    rng = np.random.default_rng(29)
    hand = rng.normal(0, .022, (21, 3)) + [0., 0., .80]
    contact = np.repeat(hand[TIPS], 8, axis=0) + rng.uniform(-.009, .009, (40, 3))
    anchor = (hand, "Right", np.eye(4), None, "attached", "co-motion")
    moved = np.eye(4)
    moved[:3, 3] = [.018, -.016, -.007]
    current = hand + moved[:3, 3]
    observed = contact + moved[:3, 3]
    wrong = moved.copy()
    wrong[2, 3] += .18
    corrected, proof = checked_contact_pose(anchor, contact, current, "Right", wrong, observed)
    np.testing.assert_allclose(corrected, moved, atol=1e-9)
    assert min(proof["primary_contact_medians_m"]) > .10
    assert max(proof["grasp_contact_medians_m"]) < 1e-9
    assert checked_contact_pose(anchor, contact, current, "Right", moved, observed) is None
    assert checked_contact_pose(anchor, contact, current, "Left", wrong, observed) is None
    assert checked_contact_pose(anchor, contact, current, "Right", wrong, observed + [.2, 0, 0]) is None
    assert checked_contact_pose(anchor, contact[:2], current, "Right", wrong, observed) is None
