from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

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
        except RevisionConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(publish, ("a", "b")))
    assert results.count(None) == 1
    assert store.snapshot().cursor.revision == 1
    assert len(store.snapshot().surfaces) == 1
