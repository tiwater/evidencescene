from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event

import numpy as np
import pytest

from evidencescene.spatial_state import RevisionConflict, SceneCapacityError, SceneStore
from evidencescene.surface.persistent_static_surface import ObservationProvenance, PersistentSurfaceSnapshot


def mesh():
    return PersistentSurfaceSnapshot(
        ready=True, reason="measured", epoch=0, version=1, coordinate_frame="table",
        vertices_m=np.eye(3), colors_rgb_u8=np.ones((3, 3), dtype=np.uint8),
        triangles=np.array([[0, 1, 2]], dtype=np.int32),
        newest_contributing_timestamp_ns=10, oldest_contributing_timestamp_ns=10,
        contributing_observations=(ObservationProvenance("observation", 10, "camera", 3),),
    )


def test_source_correction_keeps_readers_pinned_to_their_observations():
    store = SceneStore("table")
    source = mesh()
    view = store.publish_surface(store.snapshot().cursor, "surface", source, sensor_clock_id="camera/1")
    query = store.snapshot()
    assert query is view
    old = view.surfaces["surface"]
    source.vertices_m[:] = 3
    corrected = replace(source, version=2, contributing_observations=(replace(old.evidence[0], pose_revision=1),))
    new = store.publish_surface(view.cursor, "surface", corrected, sensor_clock_id="camera/1")
    assert (new.cursor.revision, old.reference.owner_version, new.surfaces["surface"].reference.owner_version) == (2, 1, 2)
    assert new.surfaces["surface"].evidence[0].timestamp_ns == old.evidence[0].timestamp_ns == 10
    assert old.evidence[0].pose_revision == 0
    np.testing.assert_array_equal(old.vertices_m, np.eye(3))
    np.testing.assert_array_equal(new.surfaces["surface"].vertices_m, source.vertices_m)
    with pytest.raises(ValueError):
        old.vertices_m.setflags(write=True)
    empty = store.reset(new.cursor)
    assert empty.cursor.epoch == 1 and not empty.surfaces
    with pytest.raises(RevisionConflict):
        store.publish_surface(new.cursor, "surface", source, sensor_clock_id="camera/1")


def test_invalid_frame_capacity_and_stale_owner_leave_head_unchanged():
    store = SceneStore("table", max_surfaces=1, max_mesh_bytes=93)
    head = store.snapshot()
    source = mesh()
    with pytest.raises(ValueError, match="frame"):
        store.publish_surface(head.cursor, "one", replace(source, coordinate_frame="elsewhere"), sensor_clock_id="cam")
    current = store.publish_surface(head.cursor, "one", source, sensor_clock_id="cam")
    with pytest.raises(RevisionConflict):
        store.publish_surface(current.cursor, "one", source, sensor_clock_id="cam")
    with pytest.raises(SceneCapacityError):
        store.publish_surface(current.cursor, "two", source, sensor_clock_id="cam")
    bigger = replace(source, version=2, triangles=np.vstack([source.triangles] * 2))
    with pytest.raises(SceneCapacityError):
        store.publish_surface(current.cursor, "one", bigger, sensor_clock_id="cam")
    assert store.snapshot() is current


def test_competing_writers_cannot_overwrite_an_unseen_commit():
    store = SceneStore("table")
    expected = store.snapshot().cursor
    start = Barrier(2)

    def publish(owner_id):
        start.wait(timeout=5)
        try:
            return store.publish_surface(expected, owner_id, mesh(), sensor_clock_id="cam")
        except RevisionConflict as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(publish, ("a", "b")))
    conflicts = [result for result in results if isinstance(result, RevisionConflict)]
    assert len(conflicts) == 1 and conflicts[0].cursor == store.snapshot().cursor
    assert store.snapshot().cursor.revision == 1
    assert len(store.snapshot().surfaces) == 1
    winner = store.snapshot().cursor
    store.reset(winner)
    assert conflicts[0].cursor == winner


def test_observability_conditioned_pose_shares_the_mesh_revision_boundary():
    from evidencescene.observability import evaluate_schur_observability_gate

    admitted = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    rejected = evaluate_schur_observability_gate(pose_jacobian_ax=np.zeros((6, 6)), candidate_pose_index=0)
    store = SceneStore("table", max_entities=1)
    initial = store.snapshot()
    source = dict(frame_id="table", source_id="tracker", observation_id="obs-1",
                  sensor_clock_id="sensor", observation_ns=100)
    transform = np.eye(4)
    tracked = store.publish_pose(initial.cursor, "cup", transform, gate=admitted, **source)
    transform[0, 3] = 2
    with pytest.raises(ValueError, match="rejected"):
        store.publish_pose(tracked.cursor, "cup", transform, gate=rejected, **source)
    with pytest.raises(SceneCapacityError):
        store.publish_pose(tracked.cursor, "other", transform, gate=admitted, **source)
    assert store.snapshot() is tracked
    scene = store.publish_surface(tracked.cursor, "tabletop", mesh(), sensor_clock_id="sensor")
    assert scene.entity_poses["cup"] is tracked.entity_poses["cup"]
    assert scene.entity_poses["cup"].scene_from_entity[0, 3] == 0
    assert scene.entity_poses["cup"].observation_ns == 100
    moved = store.publish_pose(scene.cursor, "cup", transform, gate=admitted,
                               **{**source, "observation_ns": 200, "observation_id": "obs-2"})
    assert moved.surfaces["tabletop"] is scene.surfaces["tabletop"]
    assert moved.entity_poses["cup"].revision == moved.cursor.revision
    assert moved.entity_poses["cup"].scene_from_entity[0, 3] == 2
    assert not store.reset(moved.cursor).entity_poses


def test_corrected_local_surface_and_pose_become_visible_together(tmp_path):
    import json
    from examples.shared_surface import export_entity
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import GeometryRef, ObjectSurface
    from evidencescene.surface.object_surface_fusion import RevisableSurfelMap

    owner = RevisableSurfelMap(voxel_size_m=.005, maximum_voxels=8, maximum_live_bytes=1 << 20)
    store = SceneStore("table", max_mesh_bytes=32)
    source = dict(frame_id="table", source_id="tracker", observation_id="rgbd",
                  sensor_clock_id="sensor", observation_ns=100,
                  gate=evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0))

    def capture(version, point):
        owner.update({"rgbd": ("camera", np.array([point]))})
        points, support, _ = owner.snapshot(minimum_observation_support=1, maximum_point_count=8)
        return ObjectSurface.from_points("cup", GeometryRef("fusion", 0, version), ("rgbd",), points, support)

    first = capture(1, [0., 0., 0.])
    old = store.publish_pose(store.snapshot().cursor, "cup", np.eye(4), geometry=first, **source)
    selected = store.select_surface_point(old.cursor, "cup", 0, reviewer_id="operator", reason="inspect rim")
    assert old.selected_surface_target() is None
    assert selected.selected_point.source_cursor == old.cursor
    assert selected.selected_point.support == 1
    assert store.changes_since(old.cursor).changes[0].kind == "surface_selection"
    with pytest.raises(RevisionConflict):
        store.select_surface_point(old.cursor, "cup", 0, reviewer_id="operator", reason="stale view")
    from examples.inspection_target import inspect_point
    clock = dict(reference_ns=100, reference_clock_id="sensor")
    plan = selected.assess_selected_point(maximum_age_ns=2, **clock)
    assert plan.surface_selection == selected.selected_point
    assert selected.revalidate_spatial_requirements(plan, **clock).assessment.surface_selection == plan.surface_selection
    reselected = store.select_surface_point(selected.cursor, "cup", 0, reviewer_id="other", reason="new intent")
    decision = inspect_point(reselected, plan, plan.surface_selection.entity_point_m, **clock)
    assert decision["decision"] == "invalidate_plan" and decision["scene_point_m"] is None
    assert decision["reason"] == "surface_selection_changed"
    second = capture(2, [.03, 0., 0.])
    transform = np.eye(4)
    transform[0, 3] = .2
    corrected = store.publish_pose(reselected.cursor, "cup", transform, geometry=second, **source)
    target = corrected.selected_surface_target()
    assert target.selection.geometry == first.reference and target.selection.observation_ids == ("rgbd",)
    np.testing.assert_allclose(target.scene_point_m, [.2, 0, 0])
    np.testing.assert_allclose(old.entity_poses["cup"].geometry.points_m, [[0, 0, 0]])
    np.testing.assert_allclose(corrected.entity_poses["cup"].geometry.points_m, [[.03, 0, 0]])
    assert corrected.entity_poses["cup"].scene_from_entity[0, 3] == .2
    for snapshot, x in ((corrected, .23), (old, 0)):
        path = tmp_path / f"cup-{snapshot.cursor.revision}.ply"
        query = export_entity(snapshot, "cup", path)
        lines = path.read_text().splitlines()
        assert json.loads(lines[2].removeprefix("comment ")) == query
        if snapshot is corrected:
            assert query["selected_surface_target"]["scene_point_m"] == list(target.scene_point_m)
        assert query["cursor"]["revision"] == snapshot.cursor.revision
        assert query["geometry_ref"]["owner_version"] == snapshot.entity_poses["cup"].geometry.reference.owner_version
        np.testing.assert_allclose(np.fromstring(lines[-1], sep=" "), [x, 0, 0])

    with pytest.raises(RevisionConflict):
        store.publish_pose(corrected.cursor, "cup", transform, geometry=first, **source)
    unbound = store.publish_pose(corrected.cursor, "cup", transform, **source)
    assert unbound.entity_poses["cup"].surface_points_in_scene() is None
    with pytest.raises(ValueError, match="no bound surface"):
        export_entity(unbound, "cup", tmp_path / "absent.ply")
    assert not (tmp_path / "absent.ply").exists()
    retired = store.retire_entity(unbound.cursor, "cup")
    assert retired.selected_surface_target().scene_point_m is None
    assert store.reset(retired.cursor).selected_point is None



def test_semantic_observations_are_queryable_before_localization_and_revision_pinned():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room", max_semantic_views=1)
    item = ImageCandidate("Cup", (10, 5, 30, 25))
    frame = SemanticObservation("left", "image-a", "model", "v1", 64, 48, (item,))
    old = store.publish_semantics(store.snapshot().cursor, frame)
    assert not old.entity_poses
    assert old.find_candidates("cup") == ((frame, item),)
    with pytest.raises(SceneCapacityError):
        store.publish_semantics(old.cursor, replace(frame, source_id="right"))
    empty = store.publish_semantics(old.cursor, replace(frame, observation_id="image-b", candidates=()))
    assert old.find_candidates() == ((frame, item),)
    assert empty.find_candidates() == ()
    assert not store.reset(empty.cursor).semantic_views
    with pytest.raises(ValueError):
        replace(frame, image_width=20)


def test_revision_history_returns_matching_head_and_detects_eviction_and_reset():
    store = SceneStore("room", max_history=2)
    initial = store.snapshot()
    source = replace(mesh(), coordinate_frame="room")
    one = store.publish_surface(initial.cursor, "table", source, sensor_clock_id="cam")
    two = store.publish_surface(one.cursor, "table", replace(source, version=2), sensor_clock_id="cam",
                                cause="historical_correction")
    three = store.publish_surface(two.cursor, "table", replace(source, version=3), sensor_clock_id="cam")
    batch = store.changes_since(one.cursor)
    assert batch.snapshot is three and not batch.resnapshot_required
    assert [c.cursor for c in batch.changes] == [two.cursor, three.cursor]
    correction = batch.changes[0]
    assert (correction.subject_id, correction.cause) == ("table", "historical_correction")
    assert correction.previous_geometry == one.surfaces["table"].reference
    assert correction.current_geometry == two.surfaces["table"].reference
    for invalid in (initial.cursor, replace(three.cursor, revision=4), replace(three.cursor, scene_id="other")):
        assert store.changes_since(invalid).resnapshot_required
    assert store.changes_since(three.cursor).changes == ()
    empty = store.reset(three.cursor)
    assert store.changes_since(three.cursor).resnapshot_required
    assert store.changes_since(empty.cursor).resnapshot_required is False
    assert batch.snapshot is three


def test_history_byte_budget_evicts_or_rejects_before_publication():
    store = SceneStore("table", max_history_id_bytes=5)
    initial = store.snapshot()
    one = store.publish_surface(initial.cursor, "aa", mesh(), sensor_clock_id="cam")
    two = store.publish_surface(one.cursor, "bb", mesh(), sensor_clock_id="cam")
    assert store.changes_since(initial.cursor).resnapshot_required
    assert [c.subject_id for c in store.changes_since(one.cursor).changes] == ["bb"]
    with pytest.raises(SceneCapacityError):
        store.publish_surface(two.cursor, "bb", replace(mesh(), version=2), sensor_clock_id="cam")
    assert store.snapshot() is two
    assert not store.changes_since(two.cursor).changes


def test_prompt_linked_depth_support_is_revision_and_camera_scoped():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    view = SemanticObservation("left", "frame-a", "model", "rev", 4, 4,
                               (ImageCandidate("cup", (1, 1, 3, 3)),))
    initial = store.publish_semantics(store.snapshot().cursor, view)
    mask = np.ones((4, 4), dtype=bool)
    depth = np.full((4, 4), 2.0)
    depth[1, 1] = np.nan
    args = dict(mask_id="sam-mask", mask=mask, depth_m=depth, camera_matrix=np.eye(3),
                camera_frame="left_optical", calibration_id="left-K")
    located = store.ground_candidate(initial.cursor, "left", "frame-a", 0, **args)
    loc = located.find_candidates("cup")[0][1].surface_location
    assert loc.camera_frame == "left_optical" and loc.valid_pixel_count == 3
    np.testing.assert_allclose(loc.median_xyz_m, [4, 4, 2])
    assert initial.find_candidates()[0][1].surface_location is None
    assert not located.entity_poses
    with pytest.raises(RevisionConflict):
        store.ground_candidate(located.cursor, "left", "frame-b", 0, **args)
    missing = store.ground_candidate(located.cursor, "left", "frame-a", 0, minimum_valid_pixels=4, **args)
    assert missing.find_candidates()[0][1].surface_location is None


def test_region_description_query_remains_attached_to_source_revision():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    item = ImageCandidate("Chair", (1, 1, 8, 8), description="A red chair, with black legs.")
    view = SemanticObservation("camera", "frame", "model", "v1", 10, 10, (item,))
    described = store.publish_semantics(store.snapshot().cursor, view)
    assert described.find_candidates("chair", mentions="BLACK LEGS") == ((view, item),)
    assert described.find_candidates(mentions="air") == ()
    assert described.find_candidates("table", mentions="red") == ()
    unknown = replace(view, candidates=(replace(item, description=None),))
    revised = store.publish_semantics(described.cursor, unknown)
    assert revised.find_candidates(mentions="red") == ()
    assert revised.find_candidates("chair") == ((unknown, unknown.candidates[0]),)
    assert described.find_candidates(mentions="red") == ((view, item),)


def test_filtered_candidate_indices_preserve_duplicate_regions_and_source():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    box = (1, 1, 5, 5)
    chair = ImageCandidate("chair", box)
    left = SemanticObservation("left", "abc", "model", "v1", 10, 10,
                               (ImageCandidate("table", box), chair, chair))
    right = replace(left, source_id="right", candidates=(chair,))
    snapshot = store.publish_semantics(store.snapshot().cursor, left)
    snapshot = store.publish_semantics(snapshot.cursor, right)
    assert list(snapshot.iter_candidates("chair")) == [(left, 1, chair), (left, 2, chair), (right, 0, chair)]


def test_operator_relabels_a_pinned_candidate_without_losing_model_evidence():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation, SurfaceLocation

    location = SurfaceLocation("camera", "cal", "mask", 10, (0, 0, 1))
    candidate = ImageCandidate("bag", (0, 0, 5, 5), location, "blue")
    view = SemanticObservation("left", "rgb1", "model", "v1", 10, 10, (candidate,), "sensor", 13)
    store = SceneStore("room")
    original = store.publish_semantics(store.snapshot().cursor, view)
    args = dict(label="box", reviewer_id="operator", reason="Inspected front edge")
    with pytest.raises(RevisionConflict):
        store.correct_candidate_label(original.cursor, "left", "rgb2", 0, **args)
    corrected = store.correct_candidate_label(original.cursor, "left", "rgb1", 0, **args)
    with pytest.raises(RevisionConflict):
        store.correct_candidate_label(original.cursor, "left", "rgb1", 0, **args)
    assert original.find_candidates("bag") == ((view, candidate),)
    assert not corrected.find_candidates("bag")
    source, item = corrected.find_candidates("box", mentions="blue")[0]
    assert source.observation_ns == 13 and item.surface_location == location
    assert (item.label_correction.model_label, item.label_correction.reviewer_id,
            item.label_correction.reason) == ("bag", "operator", "Inspected front edge")
    revised = store.correct_candidate_label(corrected.cursor, "left", "rgb1", 0,
                                            **{**args, "label": "case"})
    assert revised.find_candidates("case")[0][1].label_correction.model_label == "bag"
    assert store.changes_since(original.cursor).changes[0].cause == "historical_correction"


def test_concurrent_operator_retry_returns_original_receipt_until_history_eviction():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room", max_history=2)
    item = ImageCandidate("bag", (0, 0, 5, 5))
    frame = SemanticObservation("left", "rgb1", "model", "v1", 10, 10, (item,))
    before = store.publish_semantics(store.snapshot().cursor, frame)
    kwargs = dict(label="box", reviewer_id="r", reason="inspected", transaction_id="1")
    def submit(**changes):
        return store.submit_label_correction(before.cursor, "left", "rgb1", 0, **{**kwargs, **changes})

    barrier = Barrier(4)
    def retry(_):
        barrier.wait()
        return submit()

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(retry, range(4)))
    assert receipts == [store.snapshot().cursor] * 4
    assert len(store.changes_since(before.cursor).changes) == 1
    with pytest.raises(RevisionConflict):
        submit(reason="different")
    newer = store.publish_semantics(receipts[0], replace(frame, observation_id="rgb2"))
    assert submit() == receipts[0]
    store.publish_semantics(newer.cursor, replace(frame, observation_id="rgb3"))
    with pytest.raises(RevisionConflict):
        submit()


def test_depth_comparison_requires_measured_compatible_surfaces_in_a_pinned_view():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation, SurfaceLocation

    store = SceneStore("room")
    loc = SurfaceLocation("camera", "cal", "mask", 3, (0, 0, 1))
    other = replace(loc, mask_id="other", median_xyz_m=(0, 0, 2))
    item = ImageCandidate("chair", (0, 0, 2, 2), loc)
    candidates = tuple(replace(item, surface_location=x) for x in
                       (loc, other, None, replace(other, calibration_id="other-cal")))
    view = SemanticObservation("rgb", "frame", "model", "v1", 5, 5, candidates)
    snapshot = store.publish_semantics(store.snapshot().cursor, view)
    compare = snapshot.compare_candidate_depths
    result = compare("rgb", "frame", 0, 1)
    assert result.cursor == snapshot.cursor and result.first_location == loc and result.second_location == other
    assert result.order == "first_nearer" and result.second_minus_first_z_m == 1
    assert compare("rgb", "frame", 1, 0).order == "second_nearer"
    assert compare("rgb", "frame", 0, 0).order == "equal"
    for idx, reason in [(2, "missing_surface_location"), (3, "incompatible_camera_geometry")]:
        missing = compare("rgb", "frame", 0, idx)
        assert (missing.order, missing.reason, missing.second_minus_first_z_m) == ("unknown", reason, None)
    with pytest.raises(RevisionConflict):
        compare("rgb", "previous-frame", 0, 1)
    with pytest.raises(ValueError):
        compare("rgb", "frame", -1, 0)


def test_freshness_uses_acquisition_clock_even_after_a_human_correction():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation, observation_freshness

    store = SceneStore("room")
    item = ImageCandidate("bag", (0, 0, 5, 5))
    view = SemanticObservation("left", "rgb1", "model", "v1", 10, 10, (item,), "sensor", 10)
    snapshot = store.publish_semantics(store.snapshot().cursor, view)
    reviewed = store.correct_candidate_label(snapshot.cursor, "left", "rgb1", 0,
                                             label="case", reviewer_id="r", reason="inspection")
    source, _ = reviewed.find_candidates("case")[0]
    def assess(clock, time, observation=source):
        return observation_freshness(observation, reference_ns=time, reference_clock_id=clock, maximum_age_ns=4)
    assert assess("sensor", 14).status == "fresh"
    stale = assess("sensor", 15)
    assert (stale.status, stale.age_ns) == ("stale", 5)
    for unknown in (assess("sensor", 9), assess(reviewed.publication_clock_id, 14),
                    assess("sensor", 14, replace(source, observation_ns=None, sensor_clock_id=None))):
        assert (unknown.status, unknown.age_ns) == ("unknown", None)
    with pytest.raises(ValueError):
        assess("sensor", -1)


def test_late_vlm_result_cannot_replace_newer_frame_by_retrying_with_latest_cursor():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    item = ImageCandidate("chair", (0, 0, 5, 5))
    frame = SemanticObservation("left", "rgb2", "model", "v1", 10, 10, (item,), "sensor", 20)
    current = store.publish_semantics(store.snapshot().cursor, frame)
    late = replace(frame, observation_id="rgb1", observation_ns=10)
    with pytest.raises(RevisionConflict, match="acquisition time"):
        store.publish_semantics(current.cursor, late)
    assert store.snapshot() is current and store.changes_since(current.cursor).changes == ()
    independent = store.publish_semantics(current.cursor, replace(late, source_id="right"))
    corrected = store.correct_candidate_label(independent.cursor, "left", "rgb2", 0,
                                             label="stool", reviewer_id="r", reason="reviewed")
    assert corrected.find_candidates("stool")[0][0].observation_ns == 20
    later = store.publish_semantics(corrected.cursor, replace(frame, observation_ns=21))
    assert later.semantic_views["left"].observation_ns == 21
    reset = store.reset(later.cursor)
    assert store.publish_semantics(reset.cursor, late).semantic_views["left"] == late


def test_retirement_unbinds_geometry_and_reserves_identity_until_epoch_reset():
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import ObjectSurface, GeometryRef

    store = SceneStore("room", max_entities=2, max_history=1)
    pose_args = dict(frame_id="room", source_id="camera", observation_id="frame1",
                     observation_ns=1, sensor_clock_id="sensor",
                     gate=evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0))
    geometry = ObjectSurface.from_points("cup", GeometryRef("surface", 0, 1), ("frame1",), [[0, 0, 1]], [1])
    current = store.publish_pose(store.snapshot().cursor, "cup", np.eye(4), geometry=geometry, **pose_args)
    retired = store.retire_entity(current.cursor, "cup")
    change, = store.changes_since(current.cursor).changes
    assert (change.cause, change.subject_id, change.previous_geometry, change.current_geometry) == (
        "removal", "cup", geometry.reference, None)
    assert current.entity_poses["cup"].geometry == geometry
    assert retired.retired_entities == {"cup": retired.cursor.revision} and not retired.entity_poses
    other = store.publish_pose(retired.cursor, "other", np.eye(4), **pose_args)
    assert store.changes_since(current.cursor).resnapshot_required
    with pytest.raises(RevisionConflict):
        store.publish_pose(other.cursor, "cup", np.eye(4), **pose_args)
    with pytest.raises(SceneCapacityError):
        store.publish_pose(other.cursor, "third", np.eye(4), **pose_args)
    assert store.snapshot() is other
    reset = store.reset(other.cursor)
    assert not reset.retired_entities
    assert "cup" in store.publish_pose(reset.cursor, "cup", np.eye(4), **pose_args).entity_poses


def test_semantic_text_capacity_counts_utf8_across_views_and_nested_evidence():
    from evidencescene.spatial_state import ImageCandidate, LabelCorrection, SemanticObservation, SurfaceLocation

    location = SurfaceLocation("opt", "cal", "mask", 1, (0, 0, 1))
    correction = LabelCorrection("旧", "r", "实测")
    item = ImageCandidate("椅", (0, 0, 2, 2), location, "红", correction)
    view = SemanticObservation("L", "f", "m", "v", 10, 10, (item,), "t", 3)
    assert view.text_bytes == len("Lfmvt椅红optcalmask旧r实测".encode())
    store = SceneStore("room", max_semantic_text_bytes=view.text_bytes * 2)
    first = store.publish_semantics(store.snapshot().cursor, view)
    full = store.publish_semantics(first.cursor, replace(view, source_id="R"))
    with pytest.raises(SceneCapacityError):
        store.correct_candidate_label(full.cursor, "L", "f", 0, label="椅", reviewer_id="r", reason="实测!")
    assert store.snapshot() is full and not store.changes_since(full.cursor).changes
    smaller = store.publish_semantics(full.cursor, replace(view, candidates=()))
    extra = store.publish_semantics(smaller.cursor, replace(view, source_id="C", candidates=()))
    assert set(extra.semantic_views) == {"L", "R", "C"} and full.semantic_views["L"] == view


def test_candidate_association_links_exact_region_to_scoped_entity_across_frames():
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    pose = store.publish_pose(store.snapshot().cursor, "cup-1", np.eye(4), frame_id="room", source_id="tracker",
                              observation_id="track-0", sensor_clock_id="camera", observation_ns=0,
                              gate=evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0))
    candidate = ImageCandidate("cup", (0, 0, 2, 2))
    view = SemanticObservation("left", "frame-1", "model", "v1", 3, 3, (candidate, candidate))
    first = store.publish_semantics(pose.cursor, view)
    kwargs = dict(entity_id="cup-1", association_source="tracker", evidence_id="correspondences-1")
    linked = store.associate_candidate(first.cursor, "left", "frame-1", 1, **kwargs)
    assert linked.find_candidates("cup")[0][1].association is None
    link = linked.find_candidates("cup")[1][1].association
    assert linked.entity_poses[link.entity_id] is pose.entity_poses["cup-1"]
    assert link.evidence_id == "correspondences-1"
    with pytest.raises(RevisionConflict):
        store.publish_semantics(linked.cursor, replace(linked.semantic_views["left"], observation_id="frame-2"))
    second = store.publish_semantics(linked.cursor, replace(view, observation_id="frame-2"))
    assert all(c.association is None for _, c in second.find_candidates())
    again = store.associate_candidate(second.cursor, "left", "frame-2", 0,
                                      **{**kwargs, "evidence_id": "correspondences-2"})
    retired = store.retire_entity(again.cursor, "cup-1")
    historical = retired.semantic_views["left"]
    assert historical.candidates[0].association.entity_id in retired.retired_entities
    reset = store.reset(retired.cursor)
    with pytest.raises(RevisionConflict):
        store.publish_semantics(reset.cursor, historical)


def test_waiting_readers_share_the_commit_and_observe_timeouts_and_epoch_reset(monkeypatch):
    store = SceneStore("table")
    initial = store.snapshot()
    both_waiting = Event()
    wait = store._published.wait
    waiting = 0

    def observed_wait(timeout):
        # Condition.wait is entered with the publication lock held.
        nonlocal waiting
        waiting += 1
        if waiting == 2:
            both_waiting.set()
        return wait(timeout)

    monkeypatch.setattr(store._published, "wait", observed_wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        readers = [pool.submit(store.wait_for_changes, initial.cursor, 10) for _ in range(2)]
        assert both_waiting.wait(timeout=3)
        current = store.publish_surface(initial.cursor, "surface", mesh(), sensor_clock_id="camera")
        for reader in readers:
            batch = reader.result(timeout=3)
            assert batch.snapshot is current and [change.cursor for change in batch.changes] == [current.cursor]
            assert not batch.resnapshot_required
    idle = store.wait_for_changes(current.cursor, timeout=.001)
    assert idle.snapshot is current and not idle.changes and not idle.resnapshot_required
    reset = store.reset(current.cursor)
    batch = store.wait_for_changes(current.cursor, timeout=None)
    assert batch.snapshot is reset and batch.resnapshot_required


def test_tracked_mask_selects_region_only_with_sufficient_unique_overlap():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    left = ImageCandidate("cup", (0, 0, 4, 4))
    right = replace(left, bbox_xyxy=(4, 0, 8, 4))
    view = SemanticObservation("camera", "frame", "model", "v1", 8, 4, (left, right))
    mask = np.zeros((4, 8), bool)
    mask[:, 4:7] = True
    options = dict(mask_id="trackmask", minimum_iou=.75, minimum_margin=.1)
    match = view.match_owner_mask(mask, **options)
    assert (match.candidate_index, match.best_iou, match.runner_up_iou) == (1, .75, 0)
    assert match.observation_id == "frame" and match.mask_id == "trackmask"
    ambiguous = replace(view, candidates=(right, right)).match_owner_mask(mask, **options)
    assert ambiguous.candidate_index is None and ambiguous.reason == "ambiguous_overlap"
    assert view.match_owner_mask(~mask, **{**options, "minimum_iou": .9}).candidate_index is None
    assert view.match_owner_mask(np.zeros_like(mask), **options).candidate_index is None


def test_mask_prompted_detection_keeps_crop_and_full_image_coordinates():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    item = ImageCandidate("clock", (21, 12, 39, 35), crop_xyxy=(20, 10, 40, 40), crop_mask_id="mask")
    view = SemanticObservation("rgb", "frame", "detector", "v1", 50, 50, (item,))
    assert view.text_bytes == replace(view, candidates=(replace(item, crop_xyxy=None, crop_mask_id=None),)).text_bytes + 4
    with pytest.raises(ValueError):
        replace(view, image_width=39)
    with pytest.raises(ValueError):
        replace(item, bbox_xyxy=(0, 0, 18, 30))


def test_same_mask_proposal_cannot_confirm_its_own_association():
    import hashlib
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    mask = np.ones((4, 4), dtype=bool)
    digest = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
    local = ImageCandidate("clock", (0, 0, 4, 4), crop_xyxy=(0, 0, 4, 4), crop_mask_id=digest)
    view = SemanticObservation("cam", "frame", "model", "rev", 4, 4, (local,))
    opts = dict(mask_id="tracker/reference", minimum_iou=.6, minimum_margin=.1)
    single = view.match_owner_mask(mask, **opts)
    assert (single.candidate_index, single.reason, single.excluded_prompted_indices) == (
        None, "only_same_mask_proposals", (0,))
    independent = ImageCandidate("cup", (0, 0, 3, 4))
    alias = replace(local, crop_mask_id=opts["mask_id"])
    mixed = replace(view, candidates=(local, independent, alias)).match_owner_mask(mask, **opts)
    assert (mixed.candidate_index, mixed.best_iou, mixed.excluded_prompted_indices) == (1, .75, (0, 2))


def test_entity_category_conflicts_keep_both_sources_until_review():
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    snapshot = store.publish_pose(store.snapshot().cursor, "obj", np.eye(4), frame_id="room", source_id="tracker",
                                  observation_id="first", sensor_clock_id="cam", observation_ns=1,
                                  gate=evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0))
    assert snapshot.entity_category("obj").status == "unknown"
    for camera, label in (("left", "Cup"), ("right", "bowl")):
        view = SemanticObservation(camera, "frame", "model", "v1", 5, 5, (ImageCandidate(label, (0, 0, 5, 5)),))
        snapshot = store.publish_semantics(snapshot.cursor, view)
        snapshot = store.associate_candidate(snapshot.cursor, camera, "frame", 0, entity_id="obj",
                                             association_source="tracker", evidence_id=camera + "-mask")
    conflict = snapshot.entity_category("obj")
    assert conflict.status == "conflict" and conflict.label is None
    assert {e.association.view_source_id for e in conflict.evidence} == {"left", "right"}
    updated = store.correct_candidate_label(snapshot.cursor, "right", "frame", 0, label="cup",
                                            reviewer_id="operator", reason="inspected handle")
    category = updated.entity_category("obj")
    assert category.cursor == updated.cursor and (category.status, category.label) == ("consistent", "cup")
    assert category.evidence[1].correction.model_label == "bowl"
    clock = dict(reference_ns=1, reference_clock_id="cam")
    before = snapshot.assess_spatial_requirements("obj", np.eye(6)[3:], maximum_age_ns=1,
                                                  required_category="Cup", **clock)
    assert before.status == "unknown" and "entity_category_conflict" in before.missing_evidence
    after = updated.revalidate_spatial_requirements(before, **clock).assessment
    assert after.status == "satisfied" and after.category_evidence == category
    from examples.inspection_target import inspect_point

    target = (.05, 0., 0.)
    withheld = inspect_point(snapshot, before, target, **clock)
    assert withheld["decision"] == "hold" and withheld["scene_point_m"] is None
    resolved = inspect_point(updated, before, target, **clock)
    assert resolved["decision"] == "target_available" and resolved["scene_point_m"] == list(target)
    assert resolved["cursor"]["revision"] == updated.cursor.revision
    assert snapshot.entity_category("obj") == conflict
    # The right camera replaces its view; only the retained human review may
    # contribute historical evidence. Unreviewed detections remain frame-local.
    newer = store.publish_semantics(updated.cursor, replace(view, observation_id="second", candidates=()))
    review = newer.entity_category("obj", include_review_history=True).evidence[-1]
    assert review.last_current_cursor == updated.cursor
    assert review.correction.committed_cursor == category.cursor
    assert len(newer.entity_category("obj").evidence) == 1
    left = newer.semantic_views["left"]
    empty = store.publish_semantics(newer.cursor, replace(left, observation_id="new", candidates=()))
    assert empty.entity_category("obj").status == "unknown"
    retained = empty.entity_category("obj", include_review_history=True)
    assert retained.label == "cup" and len(retained.evidence) == 1
    other = store.publish_semantics(empty.cursor, replace(left, observation_id="third",
                                    candidates=(ImageCandidate("bowl", (0, 0, 5, 5)),)))
    other = store.associate_candidate(other.cursor, "left", "third", 0, entity_id="obj",
                                      association_source="tracker", evidence_id="third-mask")
    assert other.entity_category("obj", include_review_history=True).status == "conflict"
    rechecked = other.revalidate_spatial_requirements(after, **clock).assessment
    assert rechecked.status == "unknown" and rechecked.evidence.pose_revision == after.evidence.pose_revision



def test_explicit_pose_loss_preserves_identity_until_recovery_or_retirement():
    from evidencescene.observability import evaluate_schur_observability_gate

    store = SceneStore("room", max_entities=1)
    source = dict(source_id="tracker", observation_id="frame", sensor_clock_id="sensor", observation_ns=10)
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    first = store.publish_pose(store.snapshot().cursor, "obj", np.eye(4), frame_id="room", gate=gate, **source)
    with pytest.raises(RevisionConflict):
        store.publish_pose(first.cursor, "obj", np.eye(4), frame_id="room", gate=gate,
                           **(source | {"observation_ns": 9}))
    assert store.snapshot() is first
    lost = store.report_pose_unavailable(first.cursor, "obj", **{**source, "observation_ns": 11}, reason="occluded")
    assert first.is_active("obj") and lost.is_active("obj") and "obj" not in lost.entity_poses
    assert lost.unavailable_poses["obj"].reason == "occluded"
    assert lost.entity_category("obj").status == "unknown"
    with pytest.raises(RevisionConflict):
        store.publish_pose(lost.cursor, "obj", np.eye(4), frame_id="room", gate=gate, **source)
    with pytest.raises(SceneCapacityError):
        store.publish_pose(lost.cursor, "other", np.eye(4), frame_id="room", gate=gate, **source)
    recovered = store.publish_pose(lost.cursor, "obj", np.eye(4), frame_id="room", gate=gate,
                                   **{**source, "observation_ns": 12})
    assert "obj" in recovered.entity_poses and not recovered.unavailable_poses
    lost_again = store.report_pose_unavailable(recovered.cursor, "obj", **{**source, "observation_ns": 13}, reason="lost")
    retired = store.retire_entity(lost_again.cursor, "obj")
    assert not retired.is_active("obj") and not retired.unavailable_poses and "obj" in retired.retired_entities


def test_pose_admission_preserves_actual_gate_thresholds_and_rank_evidence():
    from evidencescene.observability import evaluate_schur_observability_gate

    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.diag([0., 1., 1., 1., 1., 1.]),
                                             candidate_pose_index=0, required_pose_rank=5,
                                             minimum_translational_singular_value=.25,
                                             maximum_translational_condition_number=2)
    assert gate.admitted and gate.reason == "admitted_required_rank_observable"
    store = SceneStore("room")
    snapshot = store.publish_pose(store.snapshot().cursor, "obj", np.eye(4), frame_id="room", gate=gate,
                                  source_id="tracker", observation_id="frame", sensor_clock_id="sensor", observation_ns=1)
    pose = snapshot.entity_poses["obj"]
    report = pose.admission
    assert report.criteria.required_pose_rank == pose.marginal_pose_rank == 5
    assert report.criteria.minimum_translational_singular_value == .25
    assert report.criteria.maximum_translational_condition_number == 2
    assert report.translational_min_singular_value == report.translational_condition_number == 1
    gate.rank_by_tolerance_scale.clear()
    assert dict(report.rank_by_tolerance_scale)["1x"] == 5
    gate.pose_marginal_information_6x6.fill(0)
    rows = np.eye(6)[[0, 3]]
    result = snapshot.task_observability("obj", rows)
    assert result.assessment.status_by_row == ("unobservable", "observable")
    assert result.pose_revision == snapshot.cursor.revision and result.observation_id == "frame"
    lost = store.report_pose_unavailable(snapshot.cursor, "obj", source_id="tracker", observation_id="frame2",
                                         sensor_clock_id="sensor", observation_ns=2, reason="occluded")
    missing = lost.task_observability("obj", rows)
    assert missing.cursor == lost.cursor and missing.assessment is None
    assert missing.missing_evidence == "occluded" and missing.observation_id == "frame2"
    assert snapshot.task_observability("obj", rows) == result
    policy = dict(reference_clock_id="sensor", reference_ns=4, maximum_age_ns=3)
    allowed = snapshot.assess_spatial_requirements("obj", rows[1:], **policy)
    assert allowed.status == "satisfied" and allowed.freshness.age_ns == 3
    rejected = snapshot.assess_spatial_requirements("obj", rows, **policy)
    assert rejected.status == "unsatisfied" and rejected.missing_evidence == ("task_row_0_unobservable",)
    stale = snapshot.assess_spatial_requirements("obj", rows[1:], **(policy | {"reference_ns": 5}))
    assert stale.status == "unsatisfied" and stale.missing_evidence == ("maximum_age_exceeded",)
    unknown = snapshot.assess_spatial_requirements("obj", rows[1:], **(policy | {"reference_clock_id": "host"}))
    assert unknown.status == "unknown" and unknown.missing_evidence == ("different_clock_domains",)
    unavailable = lost.assess_spatial_requirements("obj", rows[1:], **policy)
    assert unavailable.status == "unknown" and unavailable.missing_evidence == ("occluded",)



def test_free_space_queries_require_bound_depth_and_positive_local_ray_evidence():
    import hashlib
    from evidencescene.spatial_state import RegisteredDepth, SemanticObservation

    pixels = np.full((4, 4), 1000, dtype=np.uint16)
    pixels[-1, -1] = 0
    depth = RegisteredDepth("rgb_optical", "cal", hashlib.sha256(pixels.tobytes()).hexdigest(), (1, 1, 0, 0))
    store = SceneStore("room")
    view = SemanticObservation("rgb", "frame1", "model", "rev", 4, 4, (), "sensor", 17, depth)
    snapshot = store.publish_semantics(store.snapshot().cursor, view)
    args = dict(minimum_depth_m=.15, maximum_depth_m=3., uncertainty_m=.02)
    points = [[0, 0, .5], [0, 0, .99], [0, 0, 1.3], [1, 1, .5], [0, 0, .1]]
    result = snapshot.free_space_at_points("rgb", "frame1", points, pixels, **args)
    assert [p["status"] for p in result["samples"]] == ["observed_free", "unknown", "unknown", "unknown", "unknown"]
    assert result["cursor"] == snapshot.cursor and result["observation_ns"] == 17 and result["depth"] == depth
    pixels[0, 0] += 1
    with pytest.raises(RevisionConflict):
        snapshot.free_space_at_points("rgb", "frame1", points, pixels, **args)


def test_grounding_uses_the_same_depth_and_calibration_as_planner():
    import hashlib
    from evidencescene.spatial_state import ImageCandidate, RegisteredDepth, SemanticObservation

    pixels = np.full((4, 4), 1000, dtype=np.uint16)
    binding = RegisteredDepth("optical", "K", hashlib.sha256(pixels.tobytes()).hexdigest(), (1, 1, 0, 0))
    view = SemanticObservation("rgb", "frame", "vlm", "rev", 4, 4, (ImageCandidate("cup", (0, 0, 2, 2)),),
                               registered_depth=binding)
    store = SceneStore("room")
    snapshot = store.publish_semantics(store.snapshot().cursor, view)
    args = dict(mask_id="mask", mask=np.ones_like(pixels, dtype=bool), depth_mm=pixels,
                camera_matrix=np.eye(3), camera_frame="optical", calibration_id="K")
    for mismatch in (dict(depth_mm=pixels + 1), dict(camera_matrix=2 * np.eye(3)), dict(camera_frame="other"),
                     dict(calibration_id="old")):
        with pytest.raises(RevisionConflict):
            store.ground_candidate(snapshot.cursor, "rgb", "frame", 0, **(args | mismatch))
        assert store.snapshot() is snapshot
    updated = store.ground_candidate(snapshot.cursor, "rgb", "frame", 0, **args)
    location = updated.find_candidates("cup")[0][1].surface_location
    assert location.valid_pixel_count == 4 and location.median_xyz_m[2] == 1.0


def test_requirement_revalidation_tracks_pose_revision_even_after_history_eviction():
    from evidencescene.observability import evaluate_schur_observability_gate

    store = SceneStore("table", max_history=1)
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    source = dict(frame_id="table", source_id="tracker", sensor_clock_id="sensor", observation_ns=10,
                  observation_id="frame", gate=gate)
    first = store.publish_pose(store.snapshot().cursor, "cup", np.eye(4), **source)
    clock = dict(reference_ns=11, reference_clock_id="sensor")
    requirement = first.assess_spatial_requirements("cup", np.eye(6)[3:], maximum_age_ns=2, **clock)
    other = store.publish_pose(first.cursor, "bowl", np.eye(4), **source)
    store.publish_surface(other.cursor, "table", mesh(), sensor_clock_id="sensor")
    batch = store.changes_since(first.cursor)
    assert batch.resnapshot_required
    same = batch.snapshot.revalidate_spatial_requirements(requirement, **clock)
    assert same.status == "satisfied" and same.assessment.evidence.cursor == batch.snapshot.cursor
    expired = batch.snapshot.revalidate_spatial_requirements(requirement, **(clock | {"reference_ns": 13}))
    assert expired.status == "unsatisfied" and expired.assessment.freshness.age_ns == 3
    with pytest.raises(ValueError):
        batch.snapshot.revalidate_spatial_requirements(expired.assessment, **clock)
    moved = store.publish_pose(batch.snapshot.cursor, "cup", np.eye(4), **(source | {"observation_ns": 11}))
    assert moved.revalidate_spatial_requirements(requirement, **clock).reason == "task_requires_new_linearization"
    retired = store.retire_entity(moved.cursor, "cup")
    assert retired.revalidate_spatial_requirements(requirement, **clock).status == "unsatisfied"
    reset = store.reset(retired.cursor)
    assert reset.revalidate_spatial_requirements(requirement, **clock).reason == "scene_scope_changed"


def test_historical_category_query_keeps_last_review_and_reports_eviction():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    first = SemanticObservation("cam", "a", "model", "rev", 4, 4,
                                (ImageCandidate("book", (0, 0, 2, 2)),), "sensor", 10)
    store = SceneStore("room", max_history=1)
    published = store.publish_semantics(store.snapshot().cursor, first)
    reviewed = store.correct_candidate_label(published.cursor, "cam", "a", 0, label="clock",
                                             reviewer_id="human", reason="visible dial")
    assert not reviewed.past_semantic_views
    empty = replace(first, observation_id="b", candidates=(), observation_ns=11)
    current = store.publish_semantics(reviewed.cursor, empty)
    assert not current.find_candidates("clock")
    past, index, candidate = next(current.past_candidates("clock"))
    assert index == 0 and past.last_current_cursor == reviewed.cursor
    assert past.observation.observation_ns == 10 and candidate.label_correction.model_label == "book"
    again = store.publish_semantics(current.cursor, replace(empty, observation_ns=12))
    assert again.evicted_semantic_views == 1 and not list(again.past_candidates("clock"))
    assert list(current.past_candidates("clock"))
    reset = store.reset(again.cursor)
    assert not reset.past_semantic_views and reset.evicted_semantic_views == 0

    budgeted = SceneStore("room", max_semantic_text_bytes=first.text_bytes)
    a = budgeted.publish_semantics(budgeted.snapshot().cursor, first)
    b = budgeted.publish_semantics(a.cursor, empty)
    assert not b.past_semantic_views and b.evicted_semantic_views == 1


def test_task_precision_limits_use_marginal_information_and_survive_revalidation():
    from evidencescene.observability import evaluate_schur_observability_gate

    store = SceneStore("room")
    jacobian = np.diag([0, 10, 10, 200, 400, 200])
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=jacobian, candidate_pose_index=0, required_pose_rank=5)
    snap = store.publish_pose(store.snapshot().cursor, "item", np.eye(4), gate=gate, frame_id="room",
                              source_id="graph", observation_id="one", sensor_clock_id="sensor", observation_ns=1)
    from evidencescene.spatial_state import PoseTangent
    tangent = PoseTangent("entity_from_scene", "right")
    required = dict(reference_ns=1, reference_clock_id="sensor", maximum_age_ns=1, required_tangent=tangent)
    unknown = snap.assess_spatial_requirements("item", np.eye(6)[3:], **required)
    assert unknown.missing_evidence == ("missing_tangent_convention",)
    snap = store.publish_pose(snap.cursor, "item", np.eye(4), gate=gate, frame_id="room", tangent=tangent,
                              source_id="graph", observation_id="one", sensor_clock_id="sensor", observation_ns=1)
    compatible = snap.assess_spatial_requirements("item", np.eye(6)[3:], **required)
    assert compatible.status == "satisfied" and compatible.evidence.tangent == tangent
    wrong = snap.task_observability("item", np.eye(6), required_tangent=PoseTangent("scene_from_entity", "right"))
    assert wrong.assessment is None and wrong.missing_evidence == "incompatible_tangent_convention"
    clock = dict(reference_ns=1, reference_clock_id="sensor")
    rows = [[0, 0, 0, 1, 1, 0], [1, 0, 0, 0, 0, 0]]
    measured = snap.task_observability("item", rows).assessment
    assert measured.model_stddev_by_row[0] == pytest.approx(np.hypot(.005, .0025))
    assert measured.model_stddev_by_row[1] is None
    for limit, status in ((.005, "unsatisfied"), (.006, "satisfied")):
        result = snap.assess_spatial_requirements("item", rows[:1], maximum_age_ns=1,
                                                  maximum_model_stddev=[limit], **clock)
        assert result.status == status
        assert snap.revalidate_spatial_requirements(result, **clock).assessment == result
    with pytest.raises(ValueError):
        snap.assess_spatial_requirements("item", rows, maximum_age_ns=1, maximum_model_stddev=[.006], **clock)


def test_independent_observation_forecasts_only_supported_task_directions():
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import PoseTangent

    store = SceneStore("camera")
    tangent = PoseTangent("entity_from_scene", "right")
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.diag([0., 1, 1, 1, 1, 1]),
                                             candidate_pose_index=0, required_pose_rank=5)
    snap = store.publish_pose(store.snapshot().cursor, "cup", np.eye(4), frame_id="camera", gate=gate,
                              tangent=tangent, source_id="tracker", observation_id="a",
                              sensor_clock_id="sensor", observation_ns=10)
    rows = np.eye(6)[[0, 3]]
    requirements = snap.assess_spatial_requirements("cup", rows, reference_clock_id="sensor",
                                                     reference_ns=10, maximum_age_ns=2, required_tangent=tangent)
    forecast = snap.evaluate_observation(requirements, candidate_id="handle", tangent=tangent,
                                         whitened_pose_jacobian=5 * rows[:1])
    assert forecast.current.status == "unsatisfied" and forecast.predicted.status_by_row == ("observable", "observable")
    np.testing.assert_allclose(forecast.predicted.model_stddev_by_row, [.2, 1.])
    other = snap.evaluate_observation(requirements, candidate_id="body", tangent=tangent,
                                      whitened_pose_jacobian=5 * rows[1:])
    assert other.predicted.status_by_row == ("unobservable", "observable")
    assert other.predicted.model_stddev_by_row[1] == pytest.approx(1 / np.sqrt(26))
    from examples.inspection_target import choose_observation

    cheaper_handle = replace(forecast, candidate_id="alternate")
    costs = {"body": 0, "alternate": 4, "handle": 10}
    choice = choose_observation(requirements, [forecast, cheaper_handle, other], costs)
    assert choice["selected_candidate"] == "alternate"
    assert choice["candidates"][-1]["unmet_task_rows"] == [0]
    tighter = replace(requirements, maximum_model_stddev=(.1, 2.))
    assert choose_observation(tighter, [replace(forecast, current=tighter)], {"handle": 10})["selected_candidate"] is None
    with pytest.raises(ValueError):
        choose_observation(requirements, [forecast], {"handle": -1})
    assert store.snapshot() is snap and requirements.evidence.assessment.model_stddev_by_row == (None, 1.)
    with pytest.raises(RevisionConflict):
        store.reset(snap.cursor).evaluate_observation(requirements, candidate_id="handle", tangent=tangent,
                                                      whitened_pose_jacobian=rows)


def test_full_view_caption_keeps_its_source_and_shares_the_text_budget():
    from evidencescene.spatial_state import SemanticObservation

    empty = SemanticObservation("cam", "one", "model", "version", 4, 4, ())
    caption = "房间里有一张桌子"
    view = replace(empty, scene_caption=caption)
    assert view.text_bytes - empty.text_bytes == len(caption.encode())
    store = SceneStore("room", max_semantic_text_bytes=view.text_bytes)
    published = store.publish_semantics(store.snapshot().cursor, view)
    assert published.semantic_views["cam"].scene_caption == caption
    assert not published.find_candidates("桌子")
    with pytest.raises(SceneCapacityError):
        store.publish_semantics(published.cursor, replace(view, scene_caption=caption + "。"))
    assert store.snapshot() is published
    with pytest.raises(ValueError):
        replace(view, scene_caption=" ")


def test_phrase_grounding_is_query_evidence_until_independently_reviewed():
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    snap = store.publish_pose(store.snapshot().cursor, "obj", np.eye(4), gate=gate, frame_id="room",
                              source_id="tracker", observation_id="frame", sensor_clock_id="cam", observation_ns=0)
    view = SemanticObservation("rgb", "frame", "vlm", "v1", 4, 4, (
        ImageCandidate("desk", (0, 0, 2, 2)), ImageCandidate("clock", (1, 1, 3, 3), query_phrase="the clock")))
    snap = store.publish_semantics(snap.cursor, view)
    assert [i for _, i, _ in snap.iter_candidates(query_phrase="the clock")] == [1]
    snap = store.associate_candidate(snap.cursor, "rgb", "frame", 1, entity_id="obj", association_source="mask",
                                     evidence_id="overlap")
    category = snap.entity_category("obj")
    assert category.status == "unknown" and category.evidence[0].query_phrase == "the clock"
    snap = store.correct_candidate_label(snap.cursor, "rgb", "frame", 1, label="wall clock",
                                         reviewer_id="operator", reason="dial visible")
    assert snap.entity_category("obj").label == "wall clock"


def test_rgb_region_order_uses_box_edges_in_the_pinned_observation():
    from evidencescene.spatial_state import ImageCandidate, SemanticObservation

    store = SceneStore("room")
    items = tuple(ImageCandidate("cup", box) for box in [(0, 2, 3, 4), (3, 0, 5, 2), (1, 1, 4, 3)])
    view = SemanticObservation("rgb", "frame1", "model", "v1", 5, 5, items)
    snap = store.publish_semantics(store.snapshot().cursor, view)
    for pair, expected in [((0, 1), ("left", "below")), ((1, 0), ("right", "above")),
                           ((0, 2), ("overlap", "overlap"))]:
        result = snap.compare_image_regions("rgb", "frame1", *pair)
        assert (result["first_relative_to_second_x"], result["first_relative_to_second_y"]) == expected
        assert result["cursor"] == snap.cursor and result["first_bbox_xyxy"] == items[pair[0]].bbox_xyxy
    newer = store.publish_semantics(snap.cursor, replace(view, observation_id="frame2"))
    with pytest.raises(RevisionConflict):
        newer.compare_image_regions("rgb", "frame1", 0, 1)
    with pytest.raises(ValueError):
        snap.compare_image_regions("rgb", "frame1", -1, 0)


def test_inspection_rows_match_inverse_pose_right_perturbations():
    from evidencescene.observability.task_observability import inspection_point_jacobian
    from scipy.linalg import expm

    transform = np.array([[0, -1, 0, .3], [1, 0, 0, -.2], [0, 0, 1, .5], [0, 0, 0, 1.]])
    point = np.array([.04, -.02, .09, 1.])
    inv = np.linalg.inv(transform)
    step = 1e-6
    expected = []
    for direction in np.eye(6):
        generator = np.zeros((4, 4))
        x, y, z = direction[:3]
        generator[:3, :3] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
        generator[:3, 3] = direction[3:]
        plus = np.linalg.solve(inv @ expm(step * generator), point)
        minus = np.linalg.solve(inv @ expm(-step * generator), point)
        expected.append((plus[:3] - minus[:3]) / (2 * step))
    np.testing.assert_allclose(inspection_point_jacobian(transform, point[:3]), np.array(expected).T, atol=1e-9)


def test_surface_inspection_holds_through_occlusion_and_rechecks_revised_measurements():
    from examples.inspection_target import inspect_measured_surface, inspect_point
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import GeometryRef, ObjectSurface, PoseTangent

    store = SceneStore("room")
    params = dict(source_id="tracker", sensor_clock_id="sensor", frame_id="room",
                  tangent=PoseTangent("entity_from_scene", "right"),
                  gate=evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0))
    point = (.02, 0, 0)
    local = ObjectSurface.from_points("cup", GeometryRef("map", 0, 1), ("first",), [point], [3])
    first = store.publish_pose(store.snapshot().cursor, "cup", np.eye(4), observation_id="first",
                               observation_ns=1, geometry=local, **params)
    selected = store.select_surface_point(first.cursor, "cup", 0, reviewer_id="operator", reason="inspect lip")
    clock = dict(reference_clock_id="sensor", reference_ns=1)
    plan = selected.assess_selected_point(maximum_age_ns=10, **clock)
    target = inspect_point(selected, plan, point, **clock)
    assert inspect_measured_surface(selected, target, radius_m=.005)["support"] == 3
    lost = store.report_pose_unavailable(selected.cursor, "cup", source_id="tracker", observation_id="hidden",
                                         sensor_clock_id="sensor", observation_ns=2, reason="occluded")
    assert inspect_measured_surface(lost, target, radius_m=.005)["reason"] == "target_revision_changed"
    hold = inspect_point(lost, plan, point, **(clock | {"reference_ns": 2}))
    assert hold["decision"] == "hold" and hold["scene_point_m"] is None
    observed = inspect_measured_surface(lost, hold, radius_m=.005)
    assert observed["status"] == "unknown" and observed["missing_evidence"] == ["occluded"]
    moved_pose = np.eye(4)
    moved_pose[0, 3] = .2
    moved = store.publish_pose(lost.cursor, "cup", moved_pose, observation_id="returned",
                               observation_ns=3, geometry=local, cause="physical_motion", **params)
    clock["reference_ns"] = 3
    assert inspect_point(moved, plan, point, **clock)["decision"] == "invalidate_plan"
    next_plan = moved.assess_selected_point(maximum_age_ns=10, **clock)
    new_target = inspect_point(moved, next_plan, point, **clock)
    np.testing.assert_allclose(new_target["scene_point_m"], [.22, 0, 0])
    assert inspect_measured_surface(moved, new_target, radius_m=.005)["status"] == "measured"
    revised = ObjectSurface.from_points("cup", GeometryRef("map", 0, 2), ("corrected",), [[.05, 0, 0]], [2])
    corrected = store.publish_pose(moved.cursor, "cup", moved_pose, observation_id="corrected",
                                   observation_ns=3, geometry=revised, cause="historical_correction", **params)
    assert inspect_point(corrected, next_plan, point, **clock)["decision"] == "invalidate_plan"
    fresh_plan = corrected.assess_selected_point(maximum_age_ns=10, **clock)
    checked = inspect_point(corrected, fresh_plan, point, **clock)
    actual = inspect_measured_surface(corrected, checked, radius_m=.005)
    assert actual["status"] == "unknown" and actual["distance_m"] == pytest.approx(.03)
    assert actual["observation_ids"] == ("corrected",) and actual["support"] is None
    assert selected.selected_point == corrected.selected_point
