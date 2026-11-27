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
    runtime.reset()
    assert runtime.snapshot().cursor.epoch != snapshot.cursor.epoch
    assert surface.vertices_m.shape == surface.colors_rgb_u8.shape
    assert np.allclose(surface.vertices_m[:, 2], 1.0)
