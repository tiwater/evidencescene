"""In-process visualization and machine reads from one committed snapshot."""

import numpy as np

from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput


def test_sdk_geometry_survives_reset_of_live_state():
    runtime = EvidenceSceneRuntime("world", planar_cell_size_m=0.03)
    frame = RGBDFrameInput(
        camera_id="depth",
        rgb_u8=np.full((32, 32, 3), 128, dtype=np.uint8),
        depth_m=np.ones((32, 32), dtype=np.float32),
        intrinsics_3x3=np.array([[60, 0, 16], [0, 60, 16], [0, 0, 1]]),
        world_from_camera_4x4=np.eye(4),
    )
    report = runtime.ingest_rgbd_bundle(
        [frame], clock_id="test", observation_ns=1, stride=1,
        plane_hint=PlaneHint(offset_m=-1.0),
    )
    snapshot = runtime.snapshot()
    surface = snapshot.surfaces["tabletop"]
    assert report["cursor"]["revision"] == snapshot.cursor.revision
    assert "estm_path" not in report["surfaces"]["tabletop"]
    assert surface.ready and len(surface.triangles) > 0
    report["cameras"][0]["pos_m"][0] = 123
    cloud = runtime.surfels_payload()
    cloud["surfels"][0][0] = 456
    assert runtime.snapshot_dict()["cameras"][0]["pos_m"][0] == 0
    assert runtime.surfels_payload()["surfels"][0][0] != 456
    runtime.reset()
    assert runtime.snapshot().cursor.epoch != snapshot.cursor.epoch
    assert surface.vertices_m.shape == surface.colors_rgb_u8.shape
    assert np.allclose(surface.vertices_m[:, 2], 1.0)


def test_viewer_and_agent_share_a_revision_and_cannot_overwrite_a_newer_pick():
    import pytest
    from evidencescene.spatial_state import RevisionConflict

    runtime = EvidenceSceneRuntime("table")
    frame = RGBDFrameInput("camera", np.zeros((8, 8, 3), np.uint8), np.ones((8, 8)),
                           np.eye(3), np.eye(4))
    runtime.ingest_rgbd_bundle([frame], clock_id="sim", observation_ns=1, stride=1,
                               plane_hint=PlaneHint(offset_m=-1.0))
    view = runtime.surface_target_view("fixed_tabletop")
    assert len(view["points_m"]) >= 2
    args = dict(entity_id=view["entity_id"], expected_cursor=view["cursor"])
    with pytest.raises(ValueError, match="vertex"):
        runtime.select_surface_target(**args, point_index=len(view["points_m"]))
    selected = runtime.select_surface_target(**args, point_index=0)
    target = selected["selected_surface_target"]
    assert target["source_cursor"] == view["cursor"]
    assert target["geometry_ref"] == view["geometry_ref"]
    assert target["observation_ids"] == view["observation_ids"]
    plan = runtime.assess_spatial_requirements(task_mode="selected_point", expected_cursor=selected["cursor"])
    assert plan["status"] == "satisfied"
    np.testing.assert_allclose(plan["scene_point_m"], view["points_m"][0], atol=0.00001)
    with pytest.raises(RevisionConflict):
        runtime.select_surface_target(**args, point_index=1)
    assert runtime.snapshot_dict()["cursor"] == selected["cursor"]
    other = EvidenceSceneRuntime("table")
    other.ingest_rgbd_bundle([frame], clock_id="sim", observation_ns=1, stride=1,
                             plane_hint=PlaneHint(offset_m=-1.0))
    other.select_surface_target(entity_id=view["entity_id"], point_index=1)
    other_plan = other.assess_spatial_requirements(task_mode="selected_point")
    assert other_plan["cursor"]["revision"] == plan["cursor"]["revision"]
    assert other.revalidate_spatial_requirements(plan["assessment_id"])["decision"] == "invalidate_plan"
    updated = runtime.select_surface_target(entity_id=view["entity_id"], expected_cursor=selected["cursor"], point_index=1)
    with pytest.raises(RevisionConflict):
        runtime.assess_spatial_requirements(task_mode="selected_point", expected_cursor=selected["cursor"])
    check = runtime.revalidate_spatial_requirements(plan["assessment_id"])
    assert (check["decision"], check["reason"], check["scene_point_m"]) == ("invalidate_plan", "surface_selection_changed", None)
    assert runtime.changes_since(**selected["cursor"])["cursor"] == updated["cursor"]
    runtime.store.report_pose_unavailable(runtime.snapshot().cursor, view["entity_id"], source_id="camera",
                                          observation_id="lost", sensor_clock_id="sim", observation_ns=2, reason="occluded")
    missing = runtime.assess_spatial_requirements(task_mode="selected_point")
    assert (missing["status"], missing["scene_point_m"], missing["detail"]) == ("unavailable_evidence", None, "occluded")
    runtime.reset()
    with pytest.raises(RevisionConflict):
        runtime.select_surface_target(**args, point_index=1)
    assert runtime.revalidate_spatial_requirements(plan["assessment_id"])["resnapshot_required"]
    assert runtime.snapshot_dict()["cameras"] == []
    assert runtime.snapshot_dict()["observability"]["reason"] == "no_observations"


def test_point_jacobian_matches_perturbation_of_the_published_pose():
    from scipy.linalg import expm
    from evidencescene.spatial_state import PoseTangent

    transform = np.array([[0., -1., 0., 0.5], [1., 0., 0., -0.3], [0., 0., 1., 0.2], [0., 0., 0., 1.]])
    local = np.array([.21, -.32, .08, 1.])
    for name in ("scene_from_entity", "entity_from_scene"):
        pose = transform if name == "scene_from_entity" else np.linalg.inv(transform)
        for side in ("left", "right"):
            jac = PoseTangent(name, side).point_jacobian(transform, local[:3])
            for column, (x, y, z, dx, dy, dz) in enumerate(np.eye(6)):
                twist = np.array([[0, -z, y, dx], [z, 0, -x, dy], [-y, x, 0, dz], [0, 0, 0, 0]])
                step = expm(1e-7 * twist)
                perturbed = pose @ step if side == "right" else step @ pose
                forward = perturbed if name == "scene_from_entity" else np.linalg.inv(perturbed)
                delta = ((forward - transform) @ local)[:3] / 1e-7
                np.testing.assert_allclose(delta, jac[:, column], atol=1e-7)


def test_agent_can_assess_a_selection_on_a_tracked_object_and_release_the_plan():
    from evidencescene.observability import evaluate_schur_observability_gate
    from evidencescene.spatial_state import GeometryRef, ObjectSurface, PoseTangent

    runtime = EvidenceSceneRuntime("world")
    geometry = ObjectSurface.from_points("cup", GeometryRef("tracker", 0, 1), ("rgbd",), [[.02, 0, 0]], [2])
    pose = np.eye(4)
    pose[0, 3] = .3
    runtime.store.publish_pose(
        runtime.snapshot().cursor, "cup", pose, frame_id="world",
        gate=evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0),
        source_id="tracker", observation_id="rgbd", sensor_clock_id="sensor", observation_ns=10,
        geometry=geometry, tangent=PoseTangent("scene_from_entity", "right"),
    )
    view = runtime.surface_target_view("cup")
    pick = runtime.select_surface_target(entity_id="cup", point_index=0, expected_cursor=view["cursor"])
    clock = dict(reference_clock_id="sensor", reference_ns=10)
    args = dict(task_mode="selected_point", expected_cursor=pick["cursor"], **clock)
    plan = runtime.assess_spatial_requirements(**args)
    check = runtime.revalidate_spatial_requirements(plan["assessment_id"], **clock)
    assert check["decision"] == "target_available"
    np.testing.assert_allclose(check["scene_point_m"], view["points_m"][0])
    assert runtime.release_assessment(plan["assessment_id"])
    assert not runtime.release_assessment(plan["assessment_id"])
    another = runtime.assess_spatial_requirements(**args)
    assert another["assessment_id"] != plan["assessment_id"]
    assert runtime.revalidate_spatial_requirements(plan["assessment_id"])["decision"] == "invalidate_plan"


def test_snapshot_reports_the_pose_producers_rank_threshold():
    from dataclasses import replace
    from evidencescene.observability import evaluate_schur_observability_gate

    runtime = EvidenceSceneRuntime("world")
    gate = evaluate_schur_observability_gate(
        pose_jacobian_ax=np.diag([1., 1., 0., 1., 1., 1.]), candidate_pose_index=0, required_pose_rank=5,
    )
    for eid, evidence in (("cylinder", gate), ("legacy", replace(gate, criteria=None))):
        runtime.store.publish_pose(
            runtime.snapshot().cursor, eid, np.eye(4), frame_id="world", gate=evidence,
            source_id="tracker", observation_id="rgbd", sensor_clock_id="sensor", observation_ns=1,
        )
    entities = runtime.snapshot_dict()["entities"]
    measured = entities["cylinder"]["observability"]
    assert measured["required_rank"] == measured["rank"] == 5
    assert measured["status"] == "sufficient"
    assert entities["legacy"]["observability"]["required_rank"] is None
    assert entities["legacy"]["observability"]["status"] == "unknown"


def test_delayed_bundle_missing_camera_and_unsupported_targets():
    from dataclasses import replace
    import pytest
    from examples.shared_object import EXAMPLE, load_capture

    runtime = EvidenceSceneRuntime("sim_world")
    frames, options, _ = load_capture(EXAMPLE / "rgbd.npz")
    snap = runtime.ingest_rgbd_bundle(frames, **options)
    with pytest.raises(ValueError, match="predates"):
        runtime.ingest_rgbd_bundle(frames, **{**options, "observation_ns": 0})
    with pytest.raises(ValueError, match="Unsupported spatial task"):
        runtime.assess_spatial_requirements(task_mode="handel_grasp")
    handle = runtime.assess_spatial_requirements(task_mode="handle_grasp")
    assert handle["status"] == "unsatisfied" and handle["scene_point_m"] is None
    runtime.release_assessment(handle["assessment_id"])
    miss = runtime.select_surface_target(entity_id="red_cylinder", target_xyz_m=[10, 10, 10],
                                         expected_cursor=snap["cursor"])
    assert miss["status"] == "no_measured_hit"
    assert runtime.snapshot_dict()["cursor"] == snap["cursor"]
    assert runtime.snapshot_dict()["selected_surface_target"] is None
    front, wrist = frames
    one_camera = runtime.ingest_rgbd_bundle(
        [front, replace(wrist, depth_m=np.zeros_like(wrist.depth_m))], **options)
    assert one_camera["cameras_used"] == [front.camera_id]
    assert one_camera["corroborated_surfels"] == 0
    assert one_camera["observability"]["status"] == "not_observable"
