"""Multi-client demonstration of the EvidenceScene Stateful Spatial State Service.

Starts an in-process HTTP/SSE/SHM service daemon and connects three decoupled clients
to ONE shared live scene:
  1. Camera producer pushing calibrated RGB-D bundles (`scene.writer`)
  2. Human viewer reading cursor-pinned surfels & entity states (`scene.viewer`)
  3. Planning agent watching live commits (`scene.watcher`) and querying across action endpoints (`scene.queries`)
"""

from __future__ import annotations

import threading

import numpy as np

from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneHTTPServer
from evidencescene.server import SceneService
from evidencescene import (
    IngestConfig,
    RevisionConflict,
    SceneClient,
)

from evidencescene.protocol.requests import SceneOpenParams


def _tabletop_frame(left_px: int | None, observation_ns: int) -> CalibratedRGBDFrame:
    rgb = np.full((96, 96, 3), 150, dtype=np.uint8)
    depth = np.full((96, 96), 0.60, dtype=np.float32)
    if left_px is not None:
        rgb[36:60, left_px : left_px + 16] = (210, 60, 30)
        depth[36:60, left_px : left_px + 16] = 0.56
    return CalibratedRGBDFrame(
        camera_id="overhead",
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=np.array([[150.0, 0.0, 48.0], [0.0, 150.0, 48.0], [0.0, 0.0, 1.0]]),
        world_from_camera_4x4=np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.60], [0.0, 0.0, 0.0, 1.0]]
        ),
        sensor_clock_id="camera",
        observation_ns=observation_ns,
    )


def main() -> None:
    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        print(f"EvidenceScene service listening on {server.url}")

        # 1. Camera driver opens/attaches to the shared scene
        cam_client = SceneClient.connect(server.url)
        cam_scene = cam_client.open_scene("demo_cell", SceneOpenParams(frame_id="world", if_exists="attach"))
        initial_cursor = cam_scene.cursor

        # 2. Planning agent subscribes to live changes on the same scene via SSE
        observed_revisions: list[int] = []
        stop_watch = threading.Event()
        watcher_ready = threading.Event()

        def _watch_worker() -> None:
            with SceneClient.connect(server.url) as watch_client:
                w_scene = watch_client.get_scene("demo_cell")
                watcher_ready.set()
                for batch in w_scene.watcher.watch(from_cursor=initial_cursor, timeout_s=3.0, stop_event=stop_watch):
                    observed_revisions.append(batch.cursor.revision)
                    if len(observed_revisions) >= 2:
                        break

        watch_thread = threading.Thread(target=_watch_worker, daemon=True)
        watch_thread.start()
        watcher_ready.wait(timeout=2.0)

        # Camera ingests pre-action and post-action calibrated RGB-D frames over POSIX SHM
        before = cam_scene.writer.ingest_frames([_tabletop_frame(40, observation_ns=0)], config=IngestConfig(stride=1))
        after = cam_scene.writer.ingest_frames([_tabletop_frame(48, observation_ns=100_000_000)], config=IngestConfig(stride=1))

        # 3. Human viewer reads cursor-pinned surfels and paired entities
        with SceneClient.connect(server.url) as viewer_client:
            v_scene = viewer_client.get_scene("demo_cell")
            cloud = v_scene.viewer.surfels()
            paired = v_scene.queries.entities(expected_cursor=cloud.cursor)
            print(f"Viewer paired cursor rev={cloud.cursor.revision} with {len(paired.entity_states_3d)} entity")

        # 4. Planning agent queries action-endpoint delta & checks optimistic concurrency
        with SceneClient.connect(server.url) as agent_client:
            a_scene = agent_client.get_scene("demo_cell")
            delta = a_scene.queries.changes(before.cursor, after.cursor)
            for eid, change in delta.entity_deltas.items():
                dx, dy, dz = (1000.0 * v for v in change["translation_xyz_m"])
                print(f"Agent delta: {eid} {change['delta_class']} (X {dx:+.1f}, Y {dy:+.1f}, Z {dz:+.1f} mm)")

            try:
                a_scene.queries.entities(expected_cursor=before.cursor)
            except RevisionConflict as exc:
                print(f"Optimistic concurrency verified: stale cursor rejected (head rev={exc.cursor.revision})")

        watch_thread.join(timeout=3.0)
        stop_watch.set()
        cam_client.close()
        print(f"Watcher observed live committed revisions: {observed_revisions}")


if __name__ == "__main__":
    main()
