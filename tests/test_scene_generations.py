"""Regression checks for scene incarnation and write retry isolation."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from evidencescene import EffectorSpec, RobotSpec, SceneClient, SceneOpenParams
from evidencescene.protocol import RevisionConflict
from evidencescene.server import SceneHTTPServer, SceneService


def robot(width=0.08):
    return RobotSpec(effectors={"default": EffectorSpec(max_jaw_width_m=width)})


@pytest.mark.parametrize("remote", [False, True])
def test_attach_and_recreation(remote):
    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url) if remote else service.local_client()
        with client:
            first = client.open_scene("cell", SceneOpenParams(robot=robot()))
            first.reset()
            before = first.cursor
            attached = client.open_scene("cell", SceneOpenParams(robot=robot(0.05)))
            assert attached.cursor == before
            first.close()
            second = client.open_scene("cell")
            assert second.cursor.epoch > before.epoch
            with pytest.raises(RevisionConflict):
                second.queries.snapshot(at_cursor=before)
            with pytest.raises(RevisionConflict):
                second.writer.upsert_robot(robot(), expected_cursor=before)
            with pytest.raises(RevisionConflict):
                first.writer.upsert_robot(robot())
            with pytest.raises(RevisionConflict):
                attached.close()
            assert second.cursor.revision == 0


def test_reset_during_registration_cannot_erase_new_receipts(monkeypatch):
    service = SceneService()
    scene = service.local_client().open_scene("cell")
    runtime = service.get_runtime("cell")
    original = runtime.snapshot
    paused, resume = Event(), Event()

    def snapshot():
        result = original()
        if not paused.is_set():
            paused.set()
            assert resume.wait(10)
        return result

    monkeypatch.setattr(runtime, "snapshot", snapshot)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(scene.writer.upsert_robot, robot(), transaction_id="old")
        try:
            assert paused.wait(10)
            scene.reset()
            first = scene.writer.upsert_robot(robot(), transaction_id="new")
        finally:
            resume.set()
        with pytest.raises(RevisionConflict):
            old.result()
    retry = scene.writer.upsert_robot(robot(), transaction_id="new")
    assert retry.cursor == first.cursor == scene.cursor


@pytest.mark.parametrize("remote", [False, True])
def test_geometry_snapshot_after_new_robot_revision(remote):
    from evidencescene import Scene, Snapshot, SweptPathQuery
    from tests._scene_helpers import render_box_scene_rgbd

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url) if remote else service.local_client()
        with client:
            handle = client.open_scene("pinned", SceneOpenParams(robot=robot()))
            empty = Scene(handle).snapshot()
            observation, _ = render_box_scene_rgbd(
                camera_id="top", cam_pos=(0, -0.5, 0.7), target=(0, 0, 0), boxes=[],
            )
            handle.writer.ingest_frames([observation.to_calibrated_frame()])
            snapshot = Scene(handle).snapshot()
            assert isinstance(snapshot, Snapshot)
            handle.writer.upsert_robot(robot(0.06))
            for view in (empty, snapshot):
                assert view.propose_contacts("missing").cursor == view.cursor
                assert view.propose_placements("missing", item=(0.03, 0.04)).cursor == view.cursor
            motion = SweptPathQuery(
                waypoints=((0, 0, 0.1), (0, 0, 0.2)),
                tool_capsule={"p0_local_m": (0, 0, 0), "p1_local_m": (0, 0, 0.02), "radius_m": 0.01},
            )
            assert snapshot.check_clearance(motion).cursor == snapshot.cursor
            handle.reset()
            with pytest.raises(RevisionConflict):
                snapshot.propose_contacts("missing")


def test_payload_voxel_ownership_and_projection_reuse():
    from dataclasses import replace

    import numpy as np
    from evidencescene.volumetric.clearance_primitives import exclusive_payload_keys
    from tests._scene_helpers import render_box_scene_rgbd

    owners = {"load": np.array([1, 2]), "neighbor": np.array([2, 3])}
    assert exclusive_payload_keys(owners, ("load",)).tolist() == [1]
    assert exclusive_payload_keys(owners, ("load", "neighbor")).size == 0
    view, _ = render_box_scene_rgbd(camera_id="cam", cam_pos=(0, -0.5, 0.7), target=(0, 0, 0), boxes=[])
    world = view.depth_to_world()
    world.fill(0)
    np.testing.assert_equal(view.depth_to_world(), view._backproject_depth())
    updated = replace(view, depth_m=view.depth_m * 0.5)
    assert not np.array_equal(updated.depth_to_world(), view.depth_to_world())
