"""Comprehensive tests for the EvidenceScene v4 Stateful Spatial State Service architecture.

Verifies:
  1. Thin client & protocol import purity (zero cv2/scipy/server imports in fresh Python subprocess).
  2. Multi-scene lifecycle (`open_scene`, `if_exists`, `list_scenes`, `reset`, `close`).
  3. Identical Write / Query / View / Watch behavior across ALL transports:
       - In-process zero-copy (`SceneClient.in_process(service)`)
       - TCP HTTP/1.1 with POSIX Shared Memory RGB-D (`use_shm=True`)
       - TCP HTTP/1.1 with raw binary RGB-D framing (`use_shm=False`)
       - Unix domain socket (`unix:///...`) with POSIX SHM
  4. Multi-client shared state ("One Spatial State, Two Interfaces"):
       - Camera producer ingests calibrated RGB-D frames
       - Human viewer reads cursor-pinned surfels & submits provenance-tagged operator selection
       - Planning agent queries entity states, cross-action deltas, swept clearance, tool-tip clearance,
         lift evacuation, contact verification, affordances, and plan revalidation
       - Live watcher receives committed revision updates & `resnapshot_required` on reset via SSE / Condition
  5. Consistency & safety guarantees:
       - Optimistic concurrency (`expected_cursor` -> `RevisionConflict` with current cursor)
       - Historical reads (`at_cursor` -> exact historical state; evicted -> fail-closed `RevisionConflict`)
       - Idempotency (`transaction_id` replay returns cached receipt; mismatched payload -> `RevisionConflict`)
       - Zero split-brain articulation state across independent AffordanceAnalyzer instances on the same SceneStore
       - Clean server shutdown waking blocked watch subscribers promptly
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from evidencescene import (
    CalibratedRGBDFrame,
    SceneClient,
    SceneCursor,
    SceneHTTPServer,
    SceneService,
)
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.cli import main as cli_main
from evidencescene.protocol import (
    InvalidRequestError,
    RevisionConflict,
    SceneAlreadyExistsError,
    SceneNotFoundError,
)
from evidencescene.spatial_runtime import PlaneHint


def _overhead_frame(
    left_px: int | None,
    *,
    camera_id: str = "overhead",
    observation_ns: int = 0,
    clock_id: str = "cam",
    height_m: float = 0.06,
    color: tuple[int, int, int] = (210, 55, 45),
    mount: str = "head",
) -> CalibratedRGBDFrame:
    rgb = np.full((96, 96, 3), 160, dtype=np.uint8)
    depth = np.full((96, 96), 0.60, dtype=np.float32)
    if left_px is not None:
        rgb[36:60, left_px : left_px + 18] = color
        depth[36:60, left_px : left_px + 18] = float(0.60 - height_m)
    K = np.array([[150.0, 0.0, 48.0], [0.0, 150.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.60],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        mount=mount,
        sensor_clock_id=clock_id,
        observation_ns=observation_ns,
    )


def test_thin_client_and_protocol_import_zero_heavy_server_deps() -> None:
    """Importing evidencescene.client and evidencescene.protocol must not load cv2, scipy, or server internals."""
    code = (
        "import sys; "
        "from evidencescene.protocol import SceneCursor, RevisionConflict; "
        "from evidencescene.client import SceneClient; "
        "forbidden = {'cv2', 'scipy', 'evidencescene.service', 'evidencescene.spatial_runtime', "
        "'evidencescene.spatial_relations', 'evidencescene.volumetric', 'evidencescene.tracking', "
        "'evidencescene.surface', 'evidencescene.affordance'}; "
        "loaded = sorted(m for m in forbidden if m in sys.modules); "
        "assert not loaded, f'Forbidden modules loaded by thin client: {loaded}'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert proc.stdout.strip() == "OK"


@pytest.mark.parametrize("mode", ["in_process", "http_shm", "http_binary", "unix_shm"])
def test_stateful_service_full_four_planes_across_all_transports(mode: str, tmp_path) -> None:
    """Exercise Write, Query, View, and Watch planes identically over Local, HTTP+SHM, HTTP+Binary, and Unix Socket."""
    service = SceneService()
    server: SceneHTTPServer | None = None
    short_dir: Path | None = None
    try:
        if mode == "in_process":
            cam_client = SceneClient.in_process(service)
            viewer_client = SceneClient.in_process(service)
            agent_client = SceneClient.in_process(service)
        elif mode == "http_shm":
            server = SceneHTTPServer(service, host="127.0.0.1", port=0)
            server.start_background()
            cam_client = SceneClient.connect(server.url, use_shm=True)
            viewer_client = SceneClient.connect(server.url, use_shm=True)
            agent_client = SceneClient.connect(server.url, use_shm=True)
        elif mode == "http_binary":
            server = SceneHTTPServer(service, host="127.0.0.1", port=0)
            server.start_background()
            cam_client = SceneClient.connect(server.url, use_shm=False)
            viewer_client = SceneClient.connect(server.url, use_shm=False)
            agent_client = SceneClient.connect(server.url, use_shm=False)
        else:
            import tempfile
            sock = tmp_path / "evidencescene.sock"
            if len(str(sock).encode("utf-8")) >= 100:
                short_dir = Path(tempfile.mkdtemp(prefix="es_sock_"))
                sock = short_dir / "s.sock"
            server = SceneHTTPServer(service, unix_socket=sock)
            server.start_background()
            cam_client = SceneClient.connect(server.url, use_shm=True)
            viewer_client = SceneClient.connect(server.url, use_shm=True)
            agent_client = SceneClient.connect(server.url, use_shm=True)

        health = cam_client.health()
        assert health["status"] == "ok"
        assert health["protocol_version"] == "es.service.v1"

        # Multi-scene lifecycle & attach semantics
        cam_scene = cam_client.open_scene("cell_a", frame_id="world", if_exists="error")
        assert cam_scene.scene_id == "cell_a"
        with pytest.raises(SceneAlreadyExistsError):
            cam_client.open_scene("cell_a", if_exists="error")
        viewer_scene = viewer_client.open_scene("cell_a", if_exists="attach")
        agent_scene = agent_client.get_scene("cell_a")
        assert len(agent_client.list_scenes()) == 1

        # Start live background watcher on the agent client BEFORE writes arrive
        start_cursor = agent_scene.cursor
        watched_revs: list[int] = []
        resnapshot_flags: list[bool] = []
        stop_watch = threading.Event()
        watch_ready = threading.Event()

        def _watch() -> None:
            w_client = (
                SceneClient.in_process(service)
                if mode == "in_process"
                else SceneClient.connect(server.url, use_shm=(mode != "http_binary"))
            )
            try:
                w_scene = w_client.get_scene("cell_a")
                watch_ready.set()
                for batch in w_scene.watcher.watch(
                    from_cursor=start_cursor, timeout_s=4.0, poll_interval_s=0.1, stop_event=stop_watch
                ):
                    watched_revs.append(batch.cursor.revision)
                    resnapshot_flags.append(batch.resnapshot_required)
                    if batch.resnapshot_required:
                        break
            finally:
                w_client.close()

        t_watch = threading.Thread(target=_watch, daemon=True)
        t_watch.start()
        assert watch_ready.wait(timeout=2.0)

        # Plane 1 (Write): Camera ingests pre-action frame with plane hint & tracking enabled
        plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
        f0 = _overhead_frame(38, observation_ns=100_000_000)
        r1 = cam_scene.writer.ingest_frames(
            [f0],
            stride=1,
            plane_hint=plane,
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
            transaction_id="tx-ingest-1",
        )
        c1 = SceneCursor.from_any(r1["cursor"])
        assert c1.revision == 1
        assert len(r1["entity_states_3d"]) == 1
        entity_id = next(iter(r1["entity_states_3d"].keys()))

        # Idempotent retry returns identical receipt without advancing revision
        r1_dup = cam_scene.writer.ingest_frames(
            [f0],
            stride=1,
            plane_hint=plane,
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
            transaction_id="tx-ingest-1",
        )
        assert SceneCursor.from_any(r1_dup["cursor"]) == c1

        # Reusing transaction_id with different parameters raises RevisionConflict
        with pytest.raises(RevisionConflict):
            cam_scene.writer.ingest_frames(
                [f0],
                stride=2,
                plane_hint=plane,
                transaction_id="tx-ingest-1",
            )

        # Plane 3 (Viewer): reads cursor-pinned surfels and paired entities
        cloud1 = viewer_scene.viewer.surfels(expected_cursor=c1)
        assert SceneCursor.from_any(cloud1["cursor"]) == c1
        assert cloud1["total_surfels"] > 0

        # Plane 1 (Write): Human operator binds the discovered entity; shared immediately with agent!
        bound = viewer_scene.writer.bind_entity(entity_id, "overhead", (47, 48))
        assert bound["bound"] is not None
        c_bound = SceneCursor.from_any(bound["cursor"])
        assert c_bound.revision > c1.revision

        # Plane 2 (Query): Agent queries affordance on the shared entity (strictly read-only: must NOT bump revision!)
        aff = agent_scene.queries.entity_affordances(entity_id, intent="grasp")
        assert aff["entity_id"] == entity_id
        assert aff["decision"] == "ready"
        assert len(aff["proposals"]) >= 1

        # Tool-tip clearance directly above the block vs on the block surface
        tip_free = agent_scene.queries.tool_tip_clearance([0.0, 0.0, 0.25], expected_cursor=c_bound)
        assert tip_free["state"] == "observed_free"
        swept_blocked = agent_scene.queries.swept_clearance(
            waypoints=[[-0.02, 0.0, 0.04], [0.02, 0.0, 0.04]],
            tool_capsule={"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.01], "radius_m": 0.008},
            expected_cursor=c_bound,
        )
        assert swept_blocked["decision"] == "blocked"

        # Optimistic concurrency: stale expected_cursor MUST raise RevisionConflict carrying live head cursor
        with pytest.raises(RevisionConflict) as conflict_exc:
            agent_scene.queries.entity_states(expected_cursor=c1)
        assert conflict_exc.value.cursor == c_bound

        # Conflicting at_cursor & expected_cursor raises InvalidRequestError
        with pytest.raises(InvalidRequestError):
            agent_scene.queries.entity_states(at_cursor=c1, expected_cursor=c_bound)

        # Plane 1 (Write): Block moves +8 px along world X (~+32 mm)
        f1 = _overhead_frame(46, observation_ns=200_000_000)
        r2 = cam_scene.writer.ingest_frames(
            [f1],
            stride=1,
            plane_hint=plane,
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
        )
        c2 = SceneCursor.from_any(r2["cursor"])
        assert c2.revision > c_bound.revision

        # Plane 2 (Query): Agent computes cross-revision delta across c1 -> c2 (skipping intermediate bound rev!)
        delta = agent_scene.queries.scene_delta(c1, c2)
        assert entity_id in delta["entity_deltas"]
        assert delta["entity_deltas"][entity_id]["delta_class"] == "translated"
        assert delta["entity_deltas"][entity_id]["translation_xyz_m"][0] == pytest.approx(0.030, abs=0.006)

        # Historical point-in-time read at c1 still works while c2 is HEAD
        hist_states = agent_scene.queries.entity_states(at_cursor=c1)
        assert SceneCursor.from_any(hist_states["cursor"]) == c1

        # Lift evacuation check: now remove block completely in f2 and verify evacuation from old site
        f2 = _overhead_frame(None, observation_ns=300_000_000)
        r3 = cam_scene.writer.ingest_frames([f2], stride=1, plane_hint=plane, enable_entity_graph=True)
        c3 = SceneCursor.from_any(r3["cursor"])
        evac = agent_scene.queries.lift_evacuation(
            [0.0, 0.0, 0.06],
            before_cursor=c1,
            after_cursor=c3,
        )
        assert evac["state"] == "observed_free"

        # Plane 4 (Watch): Reset scene epoch and confirm watcher gets `resnapshot_required=True`
        reset_rec = cam_scene.reset(expected_cursor=c3, reason="new_episode")
        c_reset = SceneCursor.from_any(reset_rec["cursor"])
        assert c_reset.epoch == 1 and c_reset.revision == 0

        t_watch.join(timeout=4.0)
        stop_watch.set()
        assert not t_watch.is_alive()
        assert any(r >= 1 for r in watched_revs)
        assert True in resnapshot_flags

        # Querying pre-reset historical cursor fails closed with RevisionConflict
        with pytest.raises(RevisionConflict):
            agent_scene.queries.entity_states(at_cursor=c1)

        # Close scene cleanly; subsequent access raises SceneNotFoundError
        cam_scene.close()
        with pytest.raises(SceneNotFoundError):
            agent_scene.info()

        cam_client.close()
        viewer_client.close()
        agent_client.close()
    finally:
        if server is not None:
            server.stop()
        else:
            service.shutdown()
        if short_dir is not None:
            import shutil
            shutil.rmtree(short_dir, ignore_errors=True)


def test_evicted_historical_cursor_fails_closed_through_service() -> None:
    """When retained RGB-D history is evicted, historical at_cursor queries fail closed with RevisionConflict."""
    service = SceneService()
    with SceneClient.in_process(service) as client:
        scene = client.open_scene("tight_history", max_retained_rgbd_revisions=1)
        r1 = scene.writer.ingest_frames([_overhead_frame(40, observation_ns=10)], stride=1, enable_clearance_field=False)
        r2 = scene.writer.ingest_frames([_overhead_frame(None, observation_ns=20)], stride=1, enable_clearance_field=True)
        with pytest.raises(RevisionConflict):
            scene.queries.swept_clearance(
                waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
                tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
                at_cursor=r1["cursor"],
            )
        # Current revision remains queryable
        verdict = scene.queries.swept_clearance(
            waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
            tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
            expected_cursor=r2["cursor"],
        )
        assert verdict["decision"] == "clear"
    service.shutdown()


def test_affordance_articulation_baselines_shared_in_scenestore_and_cleared_on_reset() -> None:
    """Independent AffordanceAnalyzer instances on the same SceneStore share articulation baselines (zero split-brain)."""
    service = SceneService()
    rt = service.get_runtime(service.open_scene({"scene_id": "artic_shared"})["scene_id"])
    f0 = _overhead_frame(40, observation_ns=100, height_m=0.08)
    rt.ingest_frames([f0], stride=1, enable_entity_graph=True)

    ev1 = rt.create_relation_evaluator()
    ev2 = rt.create_relation_evaluator()
    aff1 = AffordanceAnalyzer(ev1)
    aff2 = AffordanceAnalyzer(ev2)

    assert aff1.register_prismatic_fixture(
        "drawer_1",
        camera_id="overhead",
        front_face_pixel_uv=(48, 48),
        pull_normal_xy=(1.0, 0.0),
    )
    # Second independent analyzer on the SAME SceneStore immediately sees drawer_1!
    assert "drawer_1" in aff2._prismatic_baselines
    v = aff2.assess_prismatic_articulation("drawer_1")
    assert v.fixture_id == "drawer_1"
    assert v.decision != "unknown"

    # Reset clears articulation baselines atomically
    rt.reset()
    assert "drawer_1" not in aff1._prismatic_baselines
    assert "drawer_1" not in aff2._prismatic_baselines
    service.shutdown()


def test_cli_status_against_running_http_server(capsys) -> None:
    """`evidencescene status --url ... --json` queries a running SceneHTTPServer."""
    service = SceneService()
    service.open_scene({"scene_id": "cli_cell", "frame_id": "world"})
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        rc = cli_main(["status", "--url", server.url, "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["health"]["status"] == "ok"
        assert [s["scene_id"] for s in payload["scenes"]] == ["cli_cell"]


def test_server_shutdown_unblocks_waiting_sse_and_longpoll_clients() -> None:
    """Shutting down SceneHTTPServer wakes blocked wait_for_changes/watch clients cleanly without hanging."""
    service = SceneService()
    server = SceneHTTPServer(service, host="127.0.0.1", port=0)
    server.start_background()
    client = SceneClient.connect(server.url)
    scene = client.open_scene("shutdown_cell")
    cur = scene.cursor

    done = threading.Event()

    def _waiter() -> None:
        try:
            scene.watcher.wait_for_changes(cur, timeout_s=30.0)
        except Exception:
            pass
        finally:
            done.set()

    t = threading.Thread(target=_waiter, daemon=True)
    t.start()
    time.sleep(0.15)
    t0 = time.monotonic()
    server.stop()
    assert done.wait(timeout=3.0), "Blocked wait_for_changes client hung on server shutdown"
    assert (time.monotonic() - t0) < 3.0
    client.close()
