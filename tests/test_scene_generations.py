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
