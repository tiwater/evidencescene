"""Stateful SceneService, 4-plane SceneClient, contract freeze, and multi-transport wire parity."""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
import numpy as np
import pytest
from scipy import ndimage
from tests._scene_helpers import assert_unverified_contact

from evidencescene import (
    ContactCheck,
    DropSlotQueryParams,
    EffectorState,
    HoldEntity,
    IngestConfig,
    LiftEvacuationCheck,
    PlaneHint,
    ReachCapabilitySpec,
    ReceptacleSpec,
    RelocationCheck,
    RobotState,
    RoiChangeQuery,
    SceneClient,
    SceneCursor,
    SweptPathQuery,
    ToolTipQuery,
    TrackConfig,
    WholeArmTrajectoryQuery,
)
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.cli import main as cli_main
from evidencescene.client import SceneHandle, SceneQueries, SceneViewer, SceneWatcher, SceneWriter
from evidencescene.protocol import (
    PROTOCOL_VERSION,
    InvalidRequestError,
    RevisionConflict,
    SceneAlreadyExistsError,
    SceneCapacityError,
    SceneNotFoundError,
)
from evidencescene.spatial_relations.geometry import _inward_inset_polygon_xy
from evidencescene.spatial_runtime import EntityMaskHint2D, EvidenceSceneRuntime
from evidencescene.volumetric import Capsule3D
from evidencescene.volumetric.tracking_4d import _scan_workspace_clusters
from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneHTTPServer, SceneService

from evidencescene.protocol.requests import ContactProposalParams, ArticulationQueryParams, SceneOpenParams


# --- Consolidated from test_v4_stateful_service.py ---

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
        "'evidencescene.spatial_relations', 'evidencescene.volumetric', "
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
        assert health.status == "ok"
        assert health.protocol_version == "es.service.v2"
        assert health.api_version == "v2"
        assert "mvcc_robot" in health.capabilities

        # Multi-scene lifecycle & attach semantics
        cam_scene = cam_client.open_scene("cell_a", SceneOpenParams(frame_id="world", if_exists="error"))
        assert cam_scene.scene_id == "cell_a"
        with pytest.raises(SceneAlreadyExistsError):
            cam_client.open_scene("cell_a", SceneOpenParams(if_exists="error"))
        viewer_scene = viewer_client.open_scene("cell_a", SceneOpenParams(if_exists="attach"))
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
        # External RGB can be projected on a declared plane before the first ingest.
        initial = agent_scene.queries.query_pixels(
            mode="rgb_ray_plane", plane_z_m=.035,
            frames=[{"camera_id": f0.camera_id, "rgb_u8": f0.rgb_u8,
                     "intrinsics_3x3": f0.intrinsics_3x3, "world_from_camera_4x4": f0.world_from_camera_4x4}],
            mask_hints=[{"camera_id": f0.camera_id, "bbox_xyxy": (38, 36, 56, 60)}],
        )
        assert initial.cursor.revision == 0 and initial.ray_plane["refined_xyz_m"][2] == .035
        assert agent_scene.queries.snapshot().cursor.revision == 0
        ingest_cfg = IngestConfig(
            stride=1,
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
        )
        r1 = cam_scene.writer.ingest_frames(
            [f0],
            config=ingest_cfg,
            plane_hint=plane,
            transaction_id="tx-ingest-1",
        )
        c1 = r1.cursor
        assert c1.revision == 1
        assert len(r1.entity_states_3d) == 1
        entity_id = next(iter(r1.entity_states_3d.keys()))

        # Idempotent retry returns identical receipt without advancing revision
        r1_dup = cam_scene.writer.ingest_frames(
            [f0],
            config=ingest_cfg,
            plane_hint=plane,
            transaction_id="tx-ingest-1",
        )
        assert r1_dup.cursor == c1

        # Reusing transaction_id with different parameters raises RevisionConflict
        with pytest.raises(RevisionConflict):
            cam_scene.writer.ingest_frames(
                [f0],
                config=IngestConfig(stride=2),
                plane_hint=plane,
                transaction_id="tx-ingest-1",
            )

        # Plane 3 (Viewer): reads cursor-pinned surfels and paired entities
        cloud1 = viewer_scene.viewer.surfels(expected_cursor=c1)
        assert cloud1.cursor == c1
        assert cloud1.data["total_surfels"] > 0

        # Plane 1 (Write): Human operator binds the discovered entity; shared immediately with agent!
        bound = viewer_scene.writer.bind_entity(entity_id, "overhead", (47, 48))
        assert bound.data["bound"] is not None
        c_bound = bound.cursor
        assert c_bound.revision > c1.revision

        # Plane 2 (Query): Agent queries contacts on the shared entity (strictly read-only: must NOT bump revision!)
        aff = agent_scene.queries.propose_contacts(entity_id, ContactProposalParams(contact_mode="auto"))
        assert aff.entity_id == entity_id
        assert_unverified_contact(aff, "tool_geometry_unavailable")
        assert len(aff.candidates) >= 1

        # Tool-tip clearance directly above the block vs on the block surface
        tip_free = agent_scene.queries.check_clearance(
            ToolTipQuery(tool_center_xyz_m=(0.0, 0.0, 0.25)),
            expected_cursor=c_bound,
        )
        assert tip_free.status == "observed_free"
        swept_blocked = agent_scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[-0.02, 0.0, 0.04], [0.02, 0.0, 0.04]],
                tool_capsule={"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.01], "radius_m": 0.008},
            ),
            expected_cursor=c_bound,
        )
        assert swept_blocked.status == "blocked"

        # Optimistic concurrency: stale expected_cursor MUST raise RevisionConflict carrying live head cursor
        with pytest.raises(RevisionConflict) as conflict_exc:
            agent_scene.queries.entities(expected_cursor=c1)
        assert conflict_exc.value.cursor == c_bound

        # Conflicting at_cursor & expected_cursor raises InvalidRequestError
        with pytest.raises(InvalidRequestError):
            agent_scene.queries.entities(at_cursor=c1, expected_cursor=c_bound)

        # Plane 1 (Write): Block moves +8 px along world X (~+32 mm)
        f1 = _overhead_frame(46, observation_ns=200_000_000)
        r2 = cam_scene.writer.ingest_frames(
            [f1],
            config=ingest_cfg,
            plane_hint=plane,
        )
        c2 = r2.cursor
        # Read-only projection of a supplied RGB-only exposure onto the retained support plane.
        rgb_only = {"camera_id": f0.camera_id, "rgb_u8": f0.rgb_u8, "intrinsics_3x3": f0.intrinsics_3x3,
                    "world_from_camera_4x4": f0.world_from_camera_4x4}
        mask = np.zeros((96, 96), dtype=bool)
        mask[36:60, 38:56] = True
        projection = agent_scene.queries.query_pixels(
            mode="rgb_ray_plane", frames=[rgb_only], at_cursor=c1,
            mask_hints=[{"camera_id": f0.camera_id, "mask_bool_hw": mask, "entity_id_hint": "patch"}],
        )
        assert projection.cursor == c1 and projection.status == "refined", projection
        assert projection.ray_plane["fabricated_depth"] is False
        assert projection.ray_plane["depth_source"] == "calibrated_rgb_ray_plane"
        assert projection.ray_plane["assumed_plane_z_m"] == pytest.approx(0., abs=.001)
        assert projection.ray_plane["detections"][0]["source_labels"] == ["patch"]
        assert agent_scene.queries.snapshot().cursor == c2
        # A stale expected_cursor must still be rejected by the pinned read.
        with pytest.raises(RevisionConflict):
            agent_scene.queries.query_pixels(mode="rgb_ray_plane", frames=[rgb_only], expected_cursor=c1)

        assert c2.revision > c_bound.revision

        # Plane 2 (Query): Agent computes cross-revision delta across c1 -> c2 (skipping intermediate bound rev!)
        delta = agent_scene.queries.changes(c1, c2)
        assert entity_id in delta.entity_deltas
        assert delta.entity_deltas[entity_id]["delta_class"] == "translated"
        assert delta.entity_deltas[entity_id]["translation_xyz_m"][0] == pytest.approx(0.030, abs=0.006)

        # Historical point-in-time read at c1 still works while c2 is HEAD
        hist_states = agent_scene.queries.entities(at_cursor=c1)
        assert hist_states.cursor == c1

        # Lift evacuation check: now remove block completely in f2 and verify evacuation from old site
        f2 = _overhead_frame(None, observation_ns=300_000_000)
        r3 = cam_scene.writer.ingest_frames(
            [f2],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=plane,
        )
        c3 = r3.cursor
        evac = agent_scene.queries.verify(
            LiftEvacuationCheck(
                reference_point_xyz_m=(0.0, 0.0, 0.06),
                before_cursor=c1,
                after_cursor=c3,
            )
        )
        assert evac.status == "observed_free"
        assert evac.passed is True

        # Plane 4 (Watch): Reset scene epoch and confirm watcher gets `resnapshot_required=True`
        reset_rec = cam_scene.reset(expected_cursor=c3, reason="new_episode")
        c_reset = reset_rec.cursor
        assert c_reset.epoch == 1 and c_reset.revision == 0

        t_watch.join(timeout=4.0)
        stop_watch.set()
        assert not t_watch.is_alive()
        assert any(r >= 1 for r in watched_revs)
        assert True in resnapshot_flags

        # Querying pre-reset historical cursor fails closed with RevisionConflict
        with pytest.raises(RevisionConflict):
            agent_scene.queries.entities(at_cursor=c1)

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
        scene = client.open_scene("tight_history", SceneOpenParams(max_retained_rgbd_revisions=1))
        r1 = scene.writer.ingest_frames(
            [_overhead_frame(40, observation_ns=10)],
            config=IngestConfig(stride=1, enable_clearance_field=False),
        )
        r2 = scene.writer.ingest_frames(
            [_overhead_frame(None, observation_ns=20)],
            config=IngestConfig(stride=1, enable_clearance_field=True),
        )
        with pytest.raises(RevisionConflict):
            scene.queries.check_clearance(
                SweptPathQuery(
                    waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
                    tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
                ),
                at_cursor=r1.cursor,
            )
        # Current revision remains queryable
        verdict = scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
                tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
            ),
            expected_cursor=r2.cursor,
        )
        assert verdict.status == "clear"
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



# --- Consolidated from test_v4_service_contract_freeze.py ---

def _overhead_scene_frame(
    boxes: list[tuple[tuple[int, int, int, int], float, tuple[int, int, int]]] = (),
    *,
    camera_id: str = "overhead",
    table_z: float = 0.0,
    cam_z: float = 0.60,
    observation_ns: int = 0,
    clock_id: str = "cam",
    pose_source: str = "calibrated_known",
    mount: str = "head",
) -> CalibratedRGBDFrame:
    rgb = np.full((96, 96, 3), 160, dtype=np.uint8)
    depth = np.full((96, 96), float(cam_z - table_z), dtype=np.float32)
    for (v0, v1, u0, u1), height_m, color in boxes:
        rgb[v0:v1, u0:u1] = color
        depth[v0:v1, u0:u1] = float(cam_z - (table_z + height_m))
    K = np.array([[150.0, 0.0, 48.0], [0.0, 150.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, float(cam_z)],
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
        pose_source=pose_source,
    )


def test_phase1_signature_and_default_contract_freeze() -> None:
    """Lock down public four-plane method inventories, parameter defaults, and keyword-only frame safety."""
    # 1. CalibratedRGBDFrame forbids positional rgb/depth swap
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    dep = np.ones((16, 16), dtype=np.float32)
    K = np.array([[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    with pytest.raises(TypeError):
        CalibratedRGBDFrame("head", rgb, dep, K, T)  # type: ignore[misc]
    cf = CalibratedRGBDFrame("head", rgb_u8=rgb, depth_m=dep, intrinsics_3x3=K, world_from_camera_4x4=T)
    assert cf.camera_id == "head" and cf.depth_m.shape == (16, 16)

    # 2. PlaneHint top-level export & explicit height_z_m without sign trap
    p1 = PlaneHint(height_z_m=0.82)
    p2 = PlaneHint.horizontal(0.82)
    assert p1.offset_m == pytest.approx(-0.82)
    assert p2.offset_m == pytest.approx(-0.82)
    assert p1.height_z_m == pytest.approx(0.82)
    p3 = PlaneHint(offset_m=-0.75)
    assert p3.height_z_m == pytest.approx(0.75)

    # 3. Runtime verify_contact defaults match ContactCheck exactly (0.022 / 0.028)
    rt_sig = inspect.signature(EvidenceSceneRuntime.verify_contact)
    chk_default = ContactCheck(contact={})
    assert rt_sig.parameters["surface_tol_m"].default == chk_default.surface_tol_m == 0.022
    assert rt_sig.parameters["free_margin_m"].default == chk_default.free_margin_m == 0.028
    verify_sig = inspect.signature(SceneQueries.verify)
    assert "check" in verify_sig.parameters

    # 4. Locked v0.13.0 orthogonal four-plane & SceneHandle public API surface (zero **options)
    expected_writer = {
        "upsert_robot",
        "update_robot",
        "ingest_frames",
        "track_step",
        "update_region_memory",
        "bind_entity",
        "update_entity",
        "upsert_receptacle",
        "upsert_fixture",
        "select_surface_target",
    }
    actual_writer = {m for m in dir(SceneWriter) if not m.startswith("_")}
    assert actual_writer == expected_writer

    expected_queries = {
        "snapshot",
        "entities",
        "query_pixels",
        "observe_roi",
        "align_vo_frame",
        "changes",
        "check_clearance",
        "propose_contacts",
        "propose_drop_slots",
        "query_articulation",
        "verify",
        "measure_precision",
    }
    actual_queries = {m for m in dir(SceneQueries) if not m.startswith("_")}
    assert actual_queries == expected_queries

    expected_viewer = {
        "surfels",
        "surface_target_view",
        "views_metadata",
        "project_active_entities",
    }
    actual_viewer = {m for m in dir(SceneViewer) if not m.startswith("_")}
    assert actual_viewer == expected_viewer

    expected_watcher = {"changes_since", "wait_for_changes", "watch"}
    actual_watcher = {m for m in dir(SceneWatcher) if not m.startswith("_")}
    assert actual_watcher == expected_watcher

    expected_handle = {"scene_id", "cursor", "info", "pin_cursor", "unpin_cursor", "pinned_cursors", "reset", "close"}
    actual_handle = {m for m in dir(SceneHandle) if not m.startswith("_")}
    assert actual_handle == expected_handle

    # Zero **options / **kwargs escape hatches on any public plane method
    for cls in (SceneWriter, SceneQueries, SceneViewer, SceneWatcher, SceneHandle):
        for m_name in dir(cls):
            if m_name.startswith("_"):
                continue
            member = getattr(cls, m_name)
            if callable(member):
                sig = inspect.signature(member)
                for p_name, param in sig.parameters.items():
                    assert param.kind != inspect.Parameter.VAR_KEYWORD, (
                        f"{cls.__name__}.{m_name} must not accept **{p_name}"
                    )

    assert hasattr(HoldEntity(), "effector_pose_se3")
    sw_default = SweptPathQuery(waypoints=())
    assert hasattr(sw_default, "exclude_support_plane_m")
    assert sw_default.held_obb == "auto"


@pytest.mark.parametrize("mode", ["in_process", "http_shm", "http_binary"])
def test_phase1_align_vo_envelope_reference_poses_and_best_proposal(mode: str) -> None:
    """Verify align_vo_frame, reference_poses_xyz_m persistence, support_plane_z_m echo, envelope & best_proposal."""
    service = SceneService()
    server: SceneHTTPServer | None = None
    try:
        if mode == "in_process":
            client = SceneClient.in_process(service)
        else:
            server = SceneHTTPServer(service, host="127.0.0.1", port=0)
            server.start_background()
            client = SceneClient.connect(server.url, use_shm=(mode == "http_shm"))

        scene = client.open_scene("freeze_cell", SceneOpenParams(frame_id="world"))
        T_ee = np.eye(4, dtype=np.float64)
        T_ee[:3, 3] = [0.05, -0.02, 0.22]

        f0 = _overhead_scene_frame(
            boxes=[((36, 60, 38, 56), 0.06, (210, 55, 45))],
            table_z=0.12,
            cam_z=0.72,
            observation_ns=100,
        )
        r1 = scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(
                stride=1,
                enable_entity_graph=True,
                enable_clearance_field=True,
            ),
            plane_hint={"height_z_m": 0.12, "owner_id": "tabletop"},
            robot_state=RobotState(
                effectors={"gripper": EffectorState(pose_se3=T_ee.tolist())},
            ),
        )
        c1 = r1.cursor
        assert r1.support_plane_z_m == pytest.approx(0.12, abs=1e-4)
        assert r1.reference_poses_xyz_m["gripper"] == pytest.approx([0.05, -0.02, 0.22], abs=1e-5)

        # Public viewer.views_metadata exposes retained historical reference poses & supporting observations
        vmeta = scene.viewer.views_metadata(at_cursor=c1)
        assert vmeta.data["camera_ids"] == ["overhead"]
        assert vmeta.data["reference_poses_xyz_m"]["gripper"] == pytest.approx([0.05, -0.02, 0.22], abs=1e-5)
        assert vmeta.data["support_plane_z_m"] == pytest.approx(0.12, abs=1e-4)
        assert "overhead" in vmeta.data["supporting"]

        # Item 1: align_vo_frame over Local / SHM / Binary + canonical typed receipt
        vo_known = scene.queries.align_vo_frame(f0, expected_cursor=c1)
        assert vo_known.status == "aligned"
        assert vo_known.accepted is True
        assert vo_known.method == "known_extrinsics"
        assert vo_known.cursor == c1

        f_blank = _overhead_scene_frame(
            boxes=[],
            table_z=0.12,
            cam_z=0.72,
            observation_ns=150,
            pose_source="unknown",
        )
        vo_abstain = scene.queries.align_vo_frame(f_blank, expected_cursor=c1)
        assert vo_abstain.status == "abstained"
        assert vo_abstain.accepted is False
        assert vo_abstain.method == "abstained"
        assert vo_abstain.reason

        # Item 6: Semantic bind_entity atomically promotes anonymous obj_0 -> "red_block" (no zombie obj_0!)
        assert "obj_0" in r1.entity_states_3d
        bound = scene.writer.bind_entity("red_block", "overhead", (47, 48))
        assert bound.data["bound"] is not None
        c_bound = bound.cursor
        states_after_bind = scene.queries.entities(expected_cursor=c_bound)
        assert "red_block" in states_after_bind.entity_states_3d
        assert "obj_0" not in states_after_bind.entity_states_3d

        # Item 3: Unified typed receipt & best_candidate on propose_contacts
        aff = scene.queries.propose_contacts("red_block", ContactProposalParams(contact_mode="auto"), expected_cursor=c_bound)
        assert_unverified_contact(aff)
        assert aff.best_candidate is not None
        assert aff.best_candidate == aff.candidates[0]
        assert aff.cursor == c_bound

        # Unified receipts across check_clearance(ToolTipQuery) and verify(ContactCheck)
        tip = scene.queries.check_clearance(
            ToolTipQuery(tool_center_xyz_m=(0.0, 0.0, 0.35)),
            expected_cursor=c_bound,
        )
        assert tip.status == "observed_free"
        assert tip.cursor == c_bound
        assert tip.data["contract_version"] == "tool_tip_clearance.v1"

        contact = scene.queries.verify(
            ContactCheck(
                contact={"contact_point_xyz_m": [0.0, 0.0, 0.18], "post_stop_state": "sustained_preload"},
            ),
            expected_cursor=c_bound,
        )
        assert contact.kind == "contact"
        # ONE canonical status; `details` deliberately excludes it.
        assert contact.status in (
            "expected_surface_contact",
            "consistent_free_motion",
            "unexpected_free_space_obstruction",
            "direction_inconsistent_contact",
            "unobserved_occlusion_contact",
            "unobserved_free_motion",
        ), contact.status
        assert contact.cursor == c_bound
        assert contact.details["contract_version"] == "evidencescene.contact_verification.v1"

        client.close()
    finally:
        if server is not None:
            server.stop()
        else:
            service.shutdown()


def test_phase1_pin_and_unpin_cursor_protects_long_horizon_milestones() -> None:
    """Pinned milestone cursors survive RGB-D/snapshot/clearance eviction across >max_retained revisions."""
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            scene = client.open_scene("long_horizon", SceneOpenParams(frame_id="world", max_retained_rgbd_revisions=2, max_pinned_cursors=2))
            r1 = scene.writer.ingest_frames(
                [_overhead_scene_frame([((36, 60, 38, 56), 0.06, (210, 55, 45))], observation_ns=10)],
                config=IngestConfig(stride=1, enable_clearance_field=True),
            )
            c1 = r1.cursor
            pin1 = scene.pin_cursor(c1, label="pre_grasp")
            assert pin1.data["pinned"] is True and pin1.data["pinned_count"] == 1

            # Ingest 5 additional distinct revisions (exceeding max_retained_rgbd_revisions=2)
            cursors: list[SceneCursor] = [c1]
            for i in range(1, 6):
                ri = scene.writer.ingest_frames(
                    [_overhead_scene_frame([((36, 60, 38 + i * 2, 56 + i * 2), 0.06, (210, 55, 45))], observation_ns=10 + i * 10)],
                    config=IngestConfig(stride=1, enable_clearance_field=True),
                )
                cursors.append(ri.cursor)

            # Unpinned early cursor c2 WAS evicted (fails closed!)
            with pytest.raises(RevisionConflict):
                scene.queries.check_clearance(
                    SweptPathQuery(
                        waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
                        tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
                    ),
                    at_cursor=cursors[1],
                )

            # Pinned milestone c1 SURVIVED eviction across Store + RGB-D pool + ClearanceField!
            hist_states = scene.queries.entities(at_cursor=c1)
            assert hist_states.cursor == c1
            hist_cf = scene.queries.check_clearance(
                SweptPathQuery(
                    waypoints=[[-0.01, 0.0, 0.04], [0.01, 0.0, 0.04]],
                    tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, 0.01], "radius_m": 0.008},
                ),
                at_cursor=c1,
            )
            assert hist_cf.status == "blocked"
            delta = scene.queries.changes(c1, cursors[-1])
            assert delta.entity_deltas

            # Bounded pin limit enforced (max_pinned_cursors=2)
            scene.pin_cursor(cursors[-1], label="post_move")
            assert len(scene.pinned_cursors().pinned_cursors) == 2
            with pytest.raises(SceneCapacityError):
                scene.pin_cursor(cursors[-2], label="too_many")

            # Unpinning frees slot and clears cleanly on reset
            unp = scene.unpin_cursor(c1)
            assert unp.data["unpinned"] is True and unp.data["pinned_count"] == 1
            scene.reset()
            assert scene.pinned_cursors().pinned_cursors == ()
    finally:
        service.shutdown()


def test_phase1_swept_clearance_exclude_support_plane_and_auto_held_obb() -> None:
    """Verify `exclude_support_plane_m` clears clean near-tabletop descents while preserving obstacle & held-OBB blocks."""
    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            scene = client.open_scene("table_clearance", SceneOpenParams(frame_id="world"))

            # 1. Empty tabletop at z=0.0; gripper tip descends to z=0.006m (6 mm above tabletop)
            f_empty = _overhead_scene_frame(boxes=[], table_z=0.0, cam_z=0.60, observation_ns=10)
            r_empty = scene.writer.ingest_frames(
                [f_empty],
                config=IngestConfig(stride=1, enable_clearance_field=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            capsule = {"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.03], "radius_m": 0.008}
            descent_wps = [[0.0, 0.0, 0.12], [0.0, 0.0, 0.006]]

            # Without support-plane exclusion: tabletop voxels block the descent
            v_default = scene.queries.check_clearance(
                SweptPathQuery(waypoints=descent_wps, tool_capsule=capsule),
                expected_cursor=r_empty.cursor,
            )
            assert v_default.status == "blocked"

            # With exclude_support_plane_m=0.010: bare tabletop voxels are excluded -> CLEAR!
            v_clear = scene.queries.check_clearance(
                SweptPathQuery(
                    waypoints=descent_wps,
                    tool_capsule=capsule,
                    exclude_support_plane_m=0.010,
                ),
                expected_cursor=r_empty.cursor,
            )
            assert v_clear.status == "clear"
            assert v_clear.metrics["excluded_support_voxel_count"] > 0

            # 2. Place a 6 cm block on the tabletop + a second tall obstacle to the right (+X)
            f_two = _overhead_scene_frame(
                boxes=[
                    ((38, 58, 22, 42), 0.06, (210, 55, 45)),   # left block (will be grasped)
                    ((38, 58, 60, 78), 0.14, (45, 90, 210)),   # right obstacle wall
                ],
                table_z=0.0,
                cam_z=0.60,
                observation_ns=20,
            )
            r_two = scene.writer.ingest_frames(
                [f_two],
                config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            # Even with exclude_support_plane_m=0.010, descending onto the obstacle STILL blocks!
            v_obs = scene.queries.check_clearance(
                SweptPathQuery(
                    waypoints=[[0.08, 0.0, 0.20], [0.08, 0.0, 0.08]],
                    tool_capsule=capsule,
                    exclude_support_plane_m=0.010,
                ),
                expected_cursor=r_two.cursor,
            )
            assert v_obs.status == "blocked"

            # 3. Bind left block as semantic "held_cube", mark held with effector_pose_se3, and test held_obb="auto"
            bound = scene.writer.bind_entity("held_cube", "overhead", (32, 48))
            assert bound.data["bound"] is not None
            held_xyz = bound.data["bound"]["world_xyz_m"]
            # Gripper grasps from slightly above the left block's top center (creating a downward lever arm)
            T_ee = np.eye(4, dtype=np.float64)
            T_ee[:3, 3] = [held_xyz[0], held_xyz[1], held_xyz[2] + 0.02]
            held_rec = scene.writer.update_entity(
                "held_cube",
                HoldEntity(
                    effector_id="panda_hand",
                    effector_pose_se3=T_ee.tolist(),
                ),
            )
            from tests._scene_helpers import publish_verified_payload
            publish_verified_payload(service, scene, "held_cube")
            assert "held_obb_tool_local" in held_rec.data["lifecycle"]["metrics"]

            # Sweep gripper high above the right obstacle (gripper itself clears z=0.17,
            # but carried held_cube hanging below tool hits the 0.14m obstacle!)
            T_start = T_ee.copy()
            T_mid = np.eye(4, dtype=np.float64)
            T_mid[:3, 3] = [held_xyz[0], held_xyz[1], 0.17]
            T_end = np.eye(4, dtype=np.float64)
            T_end[:3, 3] = [0.08, 0.0, 0.17]
            v_auto_held = scene.queries.check_clearance(
                SweptPathQuery(
                    waypoints=[T_start.tolist(), T_mid.tolist(), T_end.tolist()],
                    tool_capsule={"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.02], "radius_m": 0.008},
                    held_obb="auto",
                    exclude_support_plane_m=0.010,
                ),
                effector_id="panda_hand",
            )
            assert v_auto_held.metrics["auto_held_obb_entity_id"] == "held_cube"
            assert v_auto_held.status == "blocked"
    finally:
        service.shutdown()



# --- Consolidated from test_cap_physics_contracts.py ---

def test_query_pixels_calibrated_world_xyz_normals_validity_and_http_parity():
    """query_pixels returns exact world_xyz_m, camera-oriented PCA normal_xyz, and honest validity tags."""
    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        client = SceneClient.connect(srv.url)
        scene = client.open_scene("px_scene")
        boxes = [
            {"id": "box", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.10), "rgb": (210, 60, 40)},
        ]
        excl = np.zeros((120, 160), dtype=bool)
        excl[10:20, 10:20] = True
        f0, masks0 = render_box_scene_rgbd(
            camera_id="cam0",
            cam_pos=(0.0, -0.55, 0.45),
            target=(0.0, 0.0, 0.05),
            boxes=boxes,
            exclude_mask=excl,
            observation_ns=1_000_000_000,
        )
        # Inject an explicit invalid-depth patch at (140, 100)
        d0 = f0.depth_m.copy()
        d0[98:103, 138:143] = 0.0
        f0 = replace(f0, depth_m=d0)
        r0 = scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
        )

        # Find a clean table pixel and a clean box-top pixel
        vs_b, us_b = np.where(masks0["box"])
        u_box, v_box = int(np.median(us_b)), int(np.min(vs_b) + 5)  # top face of box
        u_tbl, v_tbl = 25, 105  # flat table pixel far from box & exclude_mask

        res = scene.queries.query_pixels(
            queries=[
                {"camera_id": "cam0", "u": u_tbl, "v": v_tbl, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": u_box, "v": v_box, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": 140, "v": 100, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": 15, "v": 15, "patch_radius_px": 2},
                {"camera_id": "cam0", "u": 999, "v": 10, "patch_radius_px": 2},
                {"camera_id": "missing_cam", "u": 40, "v": 40, "patch_radius_px": 2},
            ],
            at_cursor=r0.cursor,
        )
        assert res.query_count == 6
        assert res.valid_count == 2
        q_tbl, q_box, q_inv, q_exc, q_oob, q_miss = res.results

        # Table pixel: z ~ 0.0, normal ~ (0, 0, +1)
        assert q_tbl["validity"] == "valid"
        assert abs(q_tbl["world_xyz_m"][2]) < 0.004
        assert q_tbl["normal_xyz"] is not None
        assert q_tbl["normal_xyz"][2] > 0.98
        assert q_tbl["depth_m"] > 0.2

        # Box top pixel: z ~ 0.10, normal oriented toward camera
        assert q_box["validity"] == "valid"
        assert abs(q_box["world_xyz_m"][2] - 0.10) < 0.008
        assert q_box["normal_xyz"] is not None

        # Honest fail-closed tags (zero fabricated world_xyz_m!)
        assert q_inv["validity"] == "invalid_depth" and q_inv["world_xyz_m"] is None
        assert q_exc["validity"] == "excluded_mask" and q_exc["world_xyz_m"] is None
        assert q_oob["validity"] == "out_of_bounds" and q_oob["world_xyz_m"] is None
        assert q_miss["validity"] == "camera_not_found" and q_miss["world_xyz_m"] is None



@pytest.mark.parametrize("use_shm", [False, True])
def test_consolidated_wire_kwargs_parity_across_http_binary_and_shm(use_shm: bool) -> None:
    """Single unified HTTP+binary / HTTP+SHM wire parity matrix for v4.1-v4.12 writer & query kwargs."""
    from tests._scene_helpers import render_box_scene_rgbd
    from evidencescene.spatial_runtime import EntityMaskHint2D, PlaneHint
    from evidencescene.volumetric import Capsule3D

    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        local_client = SceneClient.in_process(svc)
        remote_client = SceneClient.connect(srv.url, use_shm=use_shm)

        boxes = [
            {"id": "tray_w0", "bounds": (-0.16, 0.16, -0.11, -0.10, 0.0, 0.05), "rgb": (140, 140, 140)},
            {"id": "tray_w1", "bounds": (-0.16, 0.16,  0.10,  0.11, 0.0, 0.05), "rgb": (140, 140, 140)},
            {"id": "tray_w2", "bounds": (-0.16, -0.15, -0.11, 0.11, 0.0, 0.05), "rgb": (140, 140, 140)},
            {"id": "tray_w3", "bounds": ( 0.15,  0.16, -0.11, 0.11, 0.0, 0.05), "rgb": (140, 140, 140)},
            {"id": "item", "bounds": (-0.09, -0.03, -0.03, 0.03, 0.0, 0.06), "rgb": (210, 70, 40)},
        ]
        f0, masks0 = render_box_scene_rgbd(
            camera_id="cam0",
            cam_pos=(0.0, -0.58, 0.62),
            target=(0.0, 0.0, 0.03),
            boxes=boxes,
            observation_ns=1_000_000_000,
        )
        sid = f"wire_matrix_{int(use_shm)}"
        sc_rem = remote_client.open_scene(sid)
        sc_loc = local_client.scene(sid)

        arm_cap = Capsule3D((0.35, 0.35, 0.10), (0.35, 0.35, 0.30), 0.03)
        res_ing = sc_rem.writer.ingest_frames(
            [f0],
            config=IngestConfig(
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
                enable_clearance_field=True,
                enable_tracking=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            robot_state=RobotState(link_capsules_world=(arm_cap,)),
            mask_hints=[EntityMaskHint2D("cam0", mask_bool_hw=masks0["item"], entity_id_hint="item")],
        )
        assert res_ing.cursor.revision >= 1

        # Register receptacle (union_with_bounds=False default) & verify drop_slots with item_yaw_rad
        sc_rem.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="tray",
                bounds_xy_m=(-0.16, 0.16, -0.11, 0.11),
                mode="container",
                union_with_bounds=False,
            )
        )
        drop_params = DropSlotQueryParams(
            item_yaw_rad=0.0,
            packing_mode="balanced",
            allow_tight_fallback=True,
        )
        ds_rem = sc_rem.queries.propose_drop_slots("tray", item=(0.08, 0.04), spec=drop_params)
        ds_loc = sc_loc.queries.propose_drop_slots("tray", item=(0.08, 0.04), spec=drop_params)
        assert ds_rem.status == ds_loc.status
        assert len(ds_rem.slots) == len(ds_loc.slots)

        # Contact proposals with preferred_reach_range_m + geometric contact_mode
        reach_spec = ReachCapabilitySpec(
            base_xy_m=(0.0, -0.45),
            r_vertical_max_m=0.75,
            preferred_reach_range_m=(0.25, 0.65),
        )
        aff_rem = sc_rem.queries.propose_contacts("item", ContactProposalParams(contact_mode="antipodal", reach_override=reach_spec))
        aff_loc = sc_loc.queries.propose_contacts("item", ContactProposalParams(contact_mode="antipodal", reach_override=reach_spec))
        assert aff_rem.status == aff_loc.status

        # Swept clearance with exclude_goal_radius_m & MVCC RobotState link capsules
        tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.06), 0.015)
        sw_query = SweptPathQuery(
            waypoints=[[0.0, -0.05, 0.22], [0.0, 0.05, 0.22]],
            tool_capsule=tool_cap,
            exclude_goal_radius_m=0.04,
        )
        sw_rem = sc_rem.queries.check_clearance(sw_query)
        sw_loc = sc_loc.queries.check_clearance(sw_query)
        assert sw_rem.status == sw_loc.status

        # query_pixels, observe_roi, and query_articulation HTTP wire parity
        px_rem = sc_rem.queries.query_pixels([{"camera_id": "cam0", "u": 80, "v": 60, "patch_radius_px": 2}])
        px_loc = sc_loc.queries.query_pixels([{"camera_id": "cam0", "u": 80, "v": 60, "patch_radius_px": 2}])
        assert px_rem.status == "ok" and px_rem.results == px_loc.results

        roi_rem = sc_rem.queries.observe_roi("cam0", bbox_px=[40, 30, 120, 90], zoom=2.0)
        roi_loc = sc_loc.queries.observe_roi("cam0", bbox_px=[40, 30, 120, 90], zoom=2.0)
        assert roi_rem.status == "ok" and roi_rem.crop_intrinsics_3x3 == roi_loc.crop_intrinsics_3x3
        roi_view_rem = sc_rem.queries.observe_roi("cam0", bbox_px=[40, 30, 120, 90], zoom=2.0, include_rgb_crop=True)
        assert roi_view_rem.status == "ok" and isinstance(roi_view_rem.rgb_png_b64, str)

        art_rem = sc_rem.queries.query_articulation("box0", ArticulationQueryParams(kind="prismatic"))
        art_loc = sc_loc.queries.query_articulation("box0", ArticulationQueryParams(kind="prismatic"))
        assert art_rem.status == art_loc.status and art_rem.kind == art_loc.kind and art_rem.state == art_loc.state

        # Ephemeral track_step(config=TrackConfig(fast=True)) parity
        f1, _ = render_box_scene_rgbd(
            camera_id="cam0",
            cam_pos=(0.0, -0.58, 0.62),
            target=(0.0, 0.0, 0.03),
            boxes=boxes,
            observation_ns=1_050_000_000,
        )
        tf = sc_rem.writer.track_step([f1], config=TrackConfig(fast=True))
        assert tf.cursor.revision >= res_ing.cursor.revision


def test_query_pixels_cursor_without_scene_id_status_entity_id_and_height_above_support() -> None:
    """query_pixels accepts {epoch, revision} cursors without scene_id and returns status, entity_id, and height_above_support_m."""
    svc, _, scene = open_in_process_scene("qp_cap_schema")
    try:
        boxes = [
            {"id": "red_cube", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), "rgb": (220, 50, 45)},
        ]
        f0, masks0 = render_box_scene_rgbd(
            camera_id="cam_head",
            cam_pos=(0.0, -0.55, 0.65),
            target=(0.0, 0.0, 0.03),
            boxes=boxes,
            observation_ns=1_000_000_000,
        )
        r0 = scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="cam_head", mask_bool_hw=masks0["red_cube"], entity_id_hint="red_cube")],
        )
        # Shorthand cursor omitting scene_id MUST work without KeyError!
        short_cur = {"epoch": r0.cursor.epoch, "revision": r0.cursor.revision}
        ys, xs = np.nonzero(masks0["red_cube"])
        u_obj, v_obj = int(np.median(xs)), int(np.median(ys))

        res = scene.queries.query_pixels(
            [
                {"camera_id": "cam_head", "u": u_obj, "v": v_obj, "patch_radius_px": 2},
                {"camera_id": "cam_head", "u": 9999, "v": 9999},
            ],
            at_cursor=short_cur,
        )
        assert res.status == "ok", res
        assert res.support_plane_z_m == pytest.approx(0.0, abs=1e-3)
        p_ok, p_oob = res.results
        assert p_ok["validity"] == "valid", p_ok
        assert p_ok["entity_id"] == "red_cube", p_ok
        assert p_ok["height_above_support_m"] is not None and p_ok["height_above_support_m"] > 0.02
        assert p_oob["validity"] == "out_of_bounds"
        assert p_oob["entity_id"] is None and p_oob["height_above_support_m"] is None
    finally:
        svc.shutdown()


def test_observe_roi_query_and_viewer_intrinsics_depth_quantiles_entities_and_png() -> None:
    """observe_roi supports cursor-pinned ROI inspection on both Plane 2 (queries) and Plane 3 (viewer with PNG)."""
    import base64
    import cv2

    svc, _, scene = open_in_process_scene("obs_roi_scene")
    try:
        boxes = [
            {"id": "mug", "bounds": (-0.04, 0.04, -0.04, 0.04, 0.0, 0.08), "rgb": (50, 120, 220)},
        ]
        f0, masks0 = render_box_scene_rgbd(
            camera_id="cam_head",
            cam_pos=(0.0, -0.55, 0.65),
            target=(0.0, 0.0, 0.04),
            boxes=boxes,
            width=160,
            height=120,
            observation_ns=1_000_000_000,
        )
        r0 = scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="cam_head", mask_bool_hw=masks0["mug"], entity_id_hint="mug")],
        )
        short_cur = {"epoch": r0.cursor.epoch, "revision": r0.cursor.revision}

        q_roi = scene.queries.observe_roi("cam_head", bbox_px=[40, 20, 120, 100], zoom=2.0, at_cursor=short_cur)
        assert q_roi.status == "ok", q_roi
        assert q_roi.bbox_px == (40.0, 20.0, 120.0, 100.0)
        assert q_roi.crop_size_hw == (160, 160)
        assert q_roi.valid_depth_fraction > 0.90
        assert q_roi.depth_quantiles_m is not None and q_roi.depth_quantiles_m["p50"] > 0.3
        assert q_roi.rgb_png_b64 is None
        assert any(e["entity_id"] == "mug" for e in q_roi.entities_in_roi), q_roi.entities_in_roi
        fx0, fy0, cx0, cy0 = f0.intrinsics_tuple
        K_crop = q_roi.crop_intrinsics_3x3
        assert K_crop is not None
        assert K_crop[0][0] == pytest.approx(float(fx0) * 2.0, rel=1e-4)
        assert K_crop[0][2] == pytest.approx((float(cx0) - 40.0) * 2.0, rel=1e-4)

        v_roi = scene.queries.observe_roi("cam_head", bbox_px=[40, 20, 120, 100], zoom=2.0, at_cursor=short_cur, include_rgb_crop=True)
        assert v_roi.status == "ok" and isinstance(v_roi.rgb_png_b64, str)
        raw_png = base64.b64decode(v_roi.rgb_png_b64)
        img = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape[:2] == (160, 160)

        missing = scene.queries.observe_roi("no_such_cam")
        assert missing.status == "camera_not_found"
    finally:
        svc.shutdown()


def test_entity_states_top_level_label_ambiguity_support_plane_and_camera_ids() -> None:
    """entities exposes top-level support_plane_z_m, camera_ids, ambiguous_entity_ids, and per-entity label_ambiguity."""
    svc, _, scene = open_in_process_scene("ent_states_meta")
    try:
        boxes = [
            {"id": "long_spoon", "bounds": (-0.08, 0.08, -0.015, 0.015, 0.0, 0.025), "rgb": (200, 175, 50)},
        ]
        f0, masks0 = render_box_scene_rgbd(
            camera_id="cam_top",
            cam_pos=(0.0, -0.45, 0.65),
            target=(0.0, 0.0, 0.01),
            boxes=boxes,
            observation_ns=1_000_000_000,
        )
        m_full = masks0["long_spoon"]
        ys, xs = np.nonzero(m_full)
        x_mid = int(np.median(xs))
        m_left = m_full.copy()
        m_left[:, x_mid + 3 :] = False
        m_right = m_full.copy()
        m_right[:, : x_mid - 3] = False

        scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(
                enable_entity_graph=True,
                stride=1,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m_left, entity_id_hint="spoon_a"),
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m_right, entity_id_hint="spoon_b"),
            ],
        )
        es = scene.queries.entities()
        assert es.support_plane_z_m == pytest.approx(0.0, abs=1e-3)
        assert es.camera_ids == ("cam_top",)
        assert len(es.ambiguous_entity_ids) >= 1, es
        for eid in es.ambiguous_entity_ids:
            assert es.entity_states_3d[eid]["label_ambiguity"] is True
        for st in es.entity_states_3d.values():
            assert isinstance(st["label_ambiguity"], bool)
    finally:
        svc.shutdown()


def test_http_shm_cursor_pin_unpin_reclamation_and_eviction_boundaries() -> None:
    """Public HTTP+SHM wire transport enforces pin survival, non-aliasing, post-unpin reclamation, and Store vs RGB-D eviction."""
    svc = SceneService()
    bx0, bx1, by0, by1 = 0.14, 0.34, -0.09, 0.09
    wt = 0.015
    slot_walls = [
        {"id": "w0", "bounds": (bx0, bx1, by0, by0 + wt, 0.0, 0.075), "rgb": (90, 120, 165)},
        {"id": "w1", "bounds": (bx0, bx1, by1 - wt, by1, 0.0, 0.075), "rgb": (90, 120, 165)},
        {"id": "w2", "bounds": (bx0, bx0 + wt, by0 + wt, by1 - wt, 0.0, 0.075), "rgb": (90, 120, 165)},
        {"id": "w3", "bounds": (bx1 - wt, bx1, by0 + wt, by1 - wt, 0.0, 0.075), "rgb": (90, 120, 165)},
    ]
    block_outside = {"id": "block", "bounds": (-0.08, -0.02, -0.03, 0.03, 0.0, 0.055), "rgb": (225, 170, 50)}
    block_inside = {"id": "block", "bounds": (0.21, 0.27, -0.03, 0.03, 0.0, 0.055), "rgb": (225, 170, 50)}
    block_outside_xyz = (-0.05, 0.0, 0.028)
    slot_center_xyz = (0.24, 0.0, 0.028)

    def _two_cam_frames(boxes_arg: list[dict[str, Any]], ts_ns: int, salt: int) -> list[CalibratedRGBDFrame]:
        obs_h, _ = render_box_scene_rgbd(
            camera_id="head",
            cam_pos=(0.10, -0.40, 0.58),
            target=(0.14, 0.0, 0.03),
            boxes=boxes_arg,
            camera_role="head",
            observation_ns=ts_ns,
        )
        obs_w, _ = render_box_scene_rgbd(
            camera_id="wrist",
            cam_pos=(0.22, -0.10, 0.50),
            target=(0.20, 0.0, 0.03),
            boxes=boxes_arg,
            camera_role="wrist",
            observation_ns=ts_ns,
        )
        out: list[CalibratedRGBDFrame] = []
        for idx_c, obs in enumerate((obs_h, obs_w)):
            rgb_s = obs.rgb.copy()
            rgb_s[0, 0, 0] = int(((salt + idx_c * 101) * 37 + 11) % 251)
            rgb_s[0, 1, 1] = int(((salt + idx_c * 101) * 53 + 7) % 251)
            fr = obs.to_calibrated_frame()
            out.append(replace(fr, rgb_u8=rgb_s))
        return out

    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        client = SceneClient.connect(srv.url, use_shm=True)
        try:
            assert client.is_local is False
            assert client._transport.use_shm is True

            # Each 2-cam 160x120 ingest is ~269 KB; 1.4 MB retains ~5 ingests and byte-evicts earlier unpinned revisions.
            sc = client.open_scene("http_shm_pin_eviction", SceneOpenParams(max_retained_rgbd_revisions=32, max_retained_rgbd_bytes=1_400_000, max_pinned_cursors=2))
            ingest_cfg = IngestConfig(stride=2, enable_clearance_field=False)
            plane_h = PlaneHint.horizontal(0.0)

            # Ingest initial epoch baseline frame (rev 1), then capture pinned milestone at rev 2 so post-unpin
            # reclamation proves BOTH RGB-D pool AND SceneStore snapshot pin release (zero retention leak).
            sc.writer.ingest_frames(
                _two_cam_frames(slot_walls + [block_outside], 500_000, salt=0),
                config=ingest_cfg,
                plane_hint=plane_h,
            )
            r1 = sc.writer.ingest_frames(
                _two_cam_frames(slot_walls + [block_outside], 1_000_000, salt=1),
                config=ingest_cfg,
                plane_hint=plane_h,
            )
            c_pin = r1.cursor
            pin_res = sc.pin_cursor(c_pin, label="milestone_before")
            assert pin_res.data["pinned"] is True
            assert pin_res.data["pinned_count"] == 1

            sc.writer.upsert_receptacle(
                ReceptacleSpec(
                    receptacle_id="tray_slot",
                    mode="container",
                    bounds_xy_m=(bx0, bx1, by0, by1),
                    floor_z_m=0.0,
                    rim_z_m=0.075,
                    wall_peel_m=0.016,
                )
            )

            # Capture an unpinned baseline cursor (step 4) and also verify label=None pin/unpin round-trip over HTTP.
            c_unpinned: SceneCursor | None = None
            for step in range(2, 5):
                ri = sc.writer.ingest_frames(
                    _two_cam_frames(slot_walls + [block_outside], step * 1_000_000, salt=step),
                    config=ingest_cfg,
                    plane_hint=plane_h,
                )
                if step == 3:
                    p_tmp = sc.pin_cursor(ri.cursor)
                    assert p_tmp.data["pinned"] is True and p_tmp.data["pinned_count"] == 2
                    u_tmp = sc.unpin_cursor(ri.cursor)
                    assert u_tmp.data["unpinned"] is True and u_tmp.data["pinned_count"] == 1
                if step == 4:
                    c_unpinned = ri.cursor
            assert c_unpinned is not None

            # Ingest enough distinct frames over HTTP+SHM to byte-evict c_unpinned while c_pin remains pinned.
            for step in range(5, 16):
                sc.writer.ingest_frames(
                    _two_cam_frames(slot_walls + [block_outside], step * 1_000_000, salt=step),
                    config=ingest_cfg,
                    plane_hint=plane_h,
                )

            # Move block from outside into tray_slot over HTTP+SHM.
            r_after = sc.writer.ingest_frames(
                _two_cam_frames(slot_walls + [block_inside], 20_000_000, salt=20),
                config=ingest_cfg,
                plane_hint=plane_h,
            )
            c_after = r_after.cursor

            rt = svc.get_runtime("http_shm_pin_eviction")
            stats_before_unpin = rt.rgbd_retention_stats()
            assert stats_before_unpin["evicted_for_bytes"] >= 4, stats_before_unpin
            assert rt.store.snapshot_at(c_pin) is not None
            assert rt.store.snapshot_at(c_unpinned) is not None

            # --- Phase 1: BEFORE unpin_cursor(c_pin) over HTTP+SHM ---
            # 1a. Pinned c_pin survived RGB-D byte eviction cleanly across all three query types.
            rel_pin = sc.queries.verify(
                RelocationCheck(entity_id="block", region_id="tray_slot", before_cursor=c_pin)
            )
            assert rel_pin.status == "verified", rel_pin
            assert rel_pin.passed is True
            assert rel_pin.metrics["before_cursor_baseline_source"] == "retained_rgbd"

            evac_pin = sc.queries.verify(
                LiftEvacuationCheck(reference_point_xyz_m=block_outside_xyz, before_cursor=c_pin)
            )
            assert evac_pin.status == "observed_free", evac_pin
            assert evac_pin.passed is True

            chg_pin = sc.queries.changes(
                before_cursor=c_pin,
                roi=RoiChangeQuery(center_xyz_m=slot_center_xyz, radius_m=0.04),
            )
            assert chg_pin.roi_change is not None
            assert chg_pin.roi_change["status"] == "changed", chg_pin.roi_change

            # 1b. Unpinned byte-evicted c_unpinned uses archived heightfield for registered receptacle,
            #     and fails closed structurally everywhere else (NO pin aliasing to c_pin!).
            rel_arch = sc.queries.verify(
                RelocationCheck(entity_id="block", region_id="tray_slot", before_cursor=c_unpinned)
            )
            assert rel_arch.status == "verified", rel_arch
            assert rel_arch.passed is True
            assert rel_arch.metrics["before_cursor_rgbd_evicted"] is True
            assert rel_arch.metrics["before_cursor_baseline_source"] == "archived_region_heightfield"

            rel_unreg = sc.queries.verify(
                RelocationCheck(entity_id="block", target_xyz_m=slot_center_xyz, before_cursor=c_unpinned)
            )
            assert rel_unreg.status == "unknown", rel_unreg
            assert rel_unreg.passed is False
            assert rel_unreg.reason == "before_cursor_evicted"
            assert rel_unreg.reobservation_hint is not None

            evac_unpinned = sc.queries.verify(
                LiftEvacuationCheck(reference_point_xyz_m=block_outside_xyz, before_cursor=c_unpinned)
            )
            assert evac_unpinned.status == "occluded_unknown", evac_unpinned
            assert evac_unpinned.passed is False
            assert evac_unpinned.reason == "evicted_rgbd_views_for_cursor"

            chg_unpinned = sc.queries.changes(
                before_cursor=c_unpinned,
                roi=RoiChangeQuery(center_xyz_m=slot_center_xyz, radius_m=0.04),
            )
            assert chg_unpinned.roi_change is not None
            assert chg_unpinned.roi_change["status"] == "unavailable", chg_unpinned.roi_change
            assert chg_unpinned.roi_change["reason"] == "evicted_rgbd_views_for_cursor"
            assert chg_unpinned.roi_change["metrics"]["before_cursor_evicted"] is True

            # Attempting to pin an already RGB-D-evicted cursor over HTTP raises RevisionConflict.
            with pytest.raises(RevisionConflict):
                sc.pin_cursor(c_unpinned, label="too_late")

            # --- Phase 2: AFTER unpin_cursor(c_pin) over HTTP+SHM ---
            unp = sc.unpin_cursor(c_pin)
            assert unp.data["unpinned"] is True
            assert unp.data["pinned_count"] == 0
            assert sc.pinned_cursors().pinned_cursors == ()

            # Ingest one more distinct frame so byte budget definitely reclaims formerly pinned c_pin (no leak).
            sc.writer.ingest_frames(
                _two_cam_frames(slot_walls + [block_inside], 21_000_000, salt=21),
                config=ingest_cfg,
                plane_hint=plane_h,
            )
            assert rt.store.snapshot_at(c_pin) is not None
            with rt._lock:
                assert rt._lookup_rgbd_views_locked(c_pin) is None

            evac_after_unpin = sc.queries.verify(
                LiftEvacuationCheck(reference_point_xyz_m=block_outside_xyz, before_cursor=c_pin)
            )
            assert evac_after_unpin.status == "occluded_unknown", evac_after_unpin
            assert evac_after_unpin.passed is False
            assert evac_after_unpin.reason == "evicted_rgbd_views_for_cursor"

            chg_after_unpin = sc.queries.changes(
                before_cursor=c_pin,
                roi=RoiChangeQuery(center_xyz_m=slot_center_xyz, radius_m=0.04),
            )
            assert chg_after_unpin.roi_change is not None
            assert chg_after_unpin.roi_change["status"] == "unavailable", chg_after_unpin.roi_change
            assert chg_after_unpin.roi_change["reason"] == "evicted_rgbd_views_for_cursor"

            rel_unreg_after_unpin = sc.queries.verify(
                RelocationCheck(entity_id="block", target_xyz_m=slot_center_xyz, before_cursor=c_pin)
            )
            assert rel_unreg_after_unpin.status == "unknown", rel_unreg_after_unpin
            assert rel_unreg_after_unpin.reason == "before_cursor_evicted"

            with pytest.raises(RevisionConflict):
                sc.pin_cursor(c_pin, label="repin_after_reclaim")

            # --- Phase 3: SceneStore snapshot eviction vs RGB-D byte eviction + cross-epoch reset over HTTP+SHM ---
            max_snaps = int(rt.store._max_retained_snapshots)
            for i in range(max_snaps + 5):
                sc.writer.update_robot(
                    RobotState(
                        robot_id="default",
                        timestamp_ns=30_000_000 + i * 1_000,
                        clock_id="sim_clock",
                    )
                )
            assert rt.store.snapshot_at(c_unpinned) is None
            assert rt.store.snapshot_at(c_pin) is None

            with pytest.raises(RevisionConflict):
                sc.queries.verify(
                    RelocationCheck(entity_id="block", region_id="tray_slot", before_cursor=c_unpinned)
                )
            with pytest.raises(RevisionConflict):
                sc.queries.verify(
                    LiftEvacuationCheck(reference_point_xyz_m=block_outside_xyz, before_cursor=c_unpinned)
                )
            with pytest.raises(RevisionConflict):
                sc.queries.changes(
                    before_cursor=c_unpinned,
                    roi=RoiChangeQuery(center_xyz_m=slot_center_xyz, radius_m=0.04),
                )
            with pytest.raises(RevisionConflict):
                sc.queries.entities(at_cursor=c_unpinned)

            # Cross-epoch reset over HTTP+SHM invalidates prior-epoch head cursor across all queries.
            r_pre_reset = sc.writer.ingest_frames(
                _two_cam_frames(slot_walls + [block_outside], 40_000_000, salt=40),
                config=ingest_cfg,
                plane_hint=plane_h,
            )
            sc.reset(reason="http_epoch_boundary")
            sc.writer.ingest_frames(
                _two_cam_frames(slot_walls + [block_inside], 50_000_000, salt=50),
                config=ingest_cfg,
                plane_hint=plane_h,
            )
            with pytest.raises(RevisionConflict):
                sc.queries.verify(
                    RelocationCheck(entity_id="block", target_xyz_m=slot_center_xyz, before_cursor=r_pre_reset.cursor)
                )
            with pytest.raises(RevisionConflict):
                sc.queries.verify(
                    LiftEvacuationCheck(reference_point_xyz_m=block_outside_xyz, before_cursor=r_pre_reset.cursor)
                )
            with pytest.raises(RevisionConflict):
                sc.queries.changes(
                    before_cursor=r_pre_reset.cursor,
                    roi=RoiChangeQuery(center_xyz_m=slot_center_xyz, radius_m=0.04),
                )
            assert c_after.epoch < sc.cursor.epoch
        finally:
            client.close()


def test_auto_held_obb_waypoint0_transform_drift_clamping_and_sam3_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """held_obb='auto' transforms pose-less held entities into waypoints[0] with drift clamping, and SAM3ConceptSegmenter.check_dependencies preflights cleanly."""
    import importlib
    import importlib.util
    import types
    from evidencescene.perception.sam3_segmenter import SAM3ConceptSegmenter

    # --- Part A: Native held_obb="auto" when RobotState binds held_entity_id WITHOUT pose_se3 ---
    boxes = [
        {"id": "carried_block", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), "rgb": (215, 70, 50)},
        {"id": "side_pillar", "bounds": (0.14, 0.22, -0.04, 0.04, 0.0, 0.16), "rgb": (60, 120, 200)},
    ]
    obs0, masks0 = render_box_scene_rgbd(
        camera_id="cam0",
        cam_pos=(0.0, -0.52, 0.56),
        target=(0.05, 0.0, 0.05),
        boxes=boxes,
        camera_role="fixed_world",
        observation_ns=1_000_000_000,
    )
    f0 = obs0.to_calibrated_frame()
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.014)

    svc = SceneService()
    with SceneClient.in_process(svc) as client:
        sc = client.open_scene("auto_held_obb_drift")
        sc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D("cam0", mask_bool_hw=masks0["carried_block"], entity_id_hint="carried_block"),
                EntityMaskHint2D("cam0", mask_bool_hw=masks0["side_pillar"], entity_id_hint="side_pillar"),
            ],
        )
        # Bind held_entity_id via RobotState WITHOUT pose_se3 (forces fallback to entity_states_3d.obb at query time)
        sc.writer.update_robot(
            RobotState(
                robot_id="default",
                effectors={"default": EffectorState(held_entity_id="carried_block")},
            )
        )

        from tests._scene_helpers import publish_verified_payload
        publish_verified_payload(svc, sc, "carried_block")
        # 1. Normal near-object start pose: OBB transformed into waypoints[0] frame (not clamped),
        #    retain the measured table at departure and the side pillar along the sweep.
        T_near0 = np.eye(4, dtype=np.float64)
        T_near0[:3, 3] = (0.0, 0.0, 0.045)
        T_lift = np.eye(4, dtype=np.float64)
        T_lift[:3, 3] = (0.0, 0.0, 0.16)
        T_hit_pillar = np.eye(4, dtype=np.float64)
        T_hit_pillar[:3, 3] = (0.14, 0.0, 0.08)

        sw_lift = sc.queries.check_clearance(
            SweptPathQuery(waypoints=(T_near0, T_lift), tool_capsule=tool_cap, held_obb="auto")
        )
        # The measured support surface touches the load at departure.
        assert sw_lift.status == "blocked", sw_lift
        assert abs(sw_lift.first_blocking_xyz_m[2]) < 0.005
        assert sw_lift.metrics["auto_held_obb_entity_id"] == "carried_block"
        assert sw_lift.metrics["held_obb_transformed_to_waypoint0"] is True
        assert sw_lift.metrics.get("held_obb_offset_clamped") is not True

        sw_hit = sc.queries.check_clearance(
            SweptPathQuery(waypoints=(T_near0, T_hit_pillar), tool_capsule=tool_cap, held_obb="auto", exclude_support_plane_m=0.01)
        )
        assert sw_hit.status == "blocked", sw_hit
        assert sw_hit.metrics["auto_held_obb_entity_id"] == "carried_block"

        # 2. Drifted effector pose far from stale tracked OBB (offset > 0.25 m):
        #    outlier clamping centers the carried OBB on waypoints[0] so it does NOT swing a giant phantom offset
        #    back across side_pillar while moving in clear space on the opposite side (x=-0.16).
        T_drift0 = np.eye(4, dtype=np.float64)
        T_drift0[:3, 3] = (-0.22, 0.0, 0.16)
        T_drift1 = np.eye(4, dtype=np.float64)
        T_drift1[:3, 3] = (-0.18, 0.0, 0.20)
        sw_drift = sc.queries.check_clearance(
            SweptPathQuery(waypoints=(T_drift0, T_drift1), tool_capsule=tool_cap, held_obb="auto")
        )
        assert sw_drift.status == "clear", sw_drift
        assert sw_drift.metrics["auto_held_obb_entity_id"] == "carried_block"
        assert sw_drift.metrics["held_obb_transformed_to_waypoint0"] is True
        assert sw_drift.metrics["held_obb_offset_clamped"] is True
        assert sw_drift.metrics["held_obb_raw_offset_m"] > 0.20

        # 3. WholeArmTrajectoryQuery with held_obb="auto" applies the exact same waypoint0 transform & drift guard.
        wa_drift = sc.queries.check_clearance(
            WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    (Capsule3D((-0.22, 0.0, 0.16), (-0.22, 0.0, 0.20), 0.012),),
                    (Capsule3D((-0.18, 0.0, 0.20), (-0.18, 0.0, 0.24), 0.012),),
                ),
                effector_poses_world=(T_drift0, T_drift1),
                held_obb="auto",
            )
        )
        assert wa_drift.status == "clear", wa_drift
        assert wa_drift.metrics["auto_held_obb_entity_id"] == "carried_block"
        assert wa_drift.metrics["held_obb_offset_clamped"] is True

    svc.shutdown()

    # --- Part B: SAM3ConceptSegmenter.check_dependencies() preflight (zero weight loading) ---
    ok_real, reason_real = SAM3ConceptSegmenter.check_dependencies()
    assert isinstance(ok_real, bool)
    assert (reason_real is None) if ok_real else (isinstance(reason_real, str) and len(reason_real) > 0)

    real_find_spec = importlib.util.find_spec
    real_import_module = importlib.import_module

    # 1. Missing torch
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "torch" else object())
    ok1, msg1 = SAM3ConceptSegmenter.check_dependencies()
    assert ok1 is False and msg1 is not None and "torch" in msg1

    # 2. Missing transformers
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "transformers" else object())
    ok2, msg2 = SAM3ConceptSegmenter.check_dependencies()
    assert ok2 is False and msg2 is not None and "transformers" in msg2

    # 3. transformers present but lacks Sam3Model / Sam3Processor
    fake_old_tf = types.ModuleType("transformers")
    fake_old_tf.__version__ = "4.49.0"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name in ("torch", "transformers") else real_find_spec(name))
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_old_tf if name == "transformers" else real_import_module(name))
    ok3, msg3 = SAM3ConceptSegmenter.check_dependencies()
    assert ok3 is False and msg3 is not None and "Sam3Model" in msg3 and "Sam3Processor" in msg3

    # 4. torch + transformers with Sam3Model & Sam3Processor present -> (True, None)
    fake_sam3_tf = types.ModuleType("transformers")
    fake_sam3_tf.__version__ = "5.1.0"
    fake_sam3_tf.Sam3Model = type("Sam3Model", (), {})  # type: ignore[attr-defined]
    fake_sam3_tf.Sam3Processor = type("Sam3Processor", (), {})  # type: ignore[attr-defined]
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_sam3_tf if name == "transformers" else real_import_module(name))
    ok4, msg4 = SAM3ConceptSegmenter.check_dependencies()
    assert ok4 is True and msg4 is None



def test_ingest_replay_rejects_changed_mask_derivation():
    from dataclasses import replace
    from evidencescene.volumetric import EntityMaskHint2D

    scene = SceneClient.in_process(SceneService()).open_scene("mask_origin_replay")
    frame = _overhead_frame(38, observation_ns=100_000_000)
    mask = np.zeros_like(frame.depth_m, dtype=bool)
    mask[36:60, 38:56] = True
    hint = EntityMaskHint2D(frame.camera_id, mask_bool_hw=mask, mask_derivation="spatial_prompt")

    def ingest(mask):
        return scene.writer.ingest_frames([frame], mask_hints=[mask], transaction_id="mask-origin")
    original = ingest(hint)
    assert ingest(hint).cursor == original.cursor
    with pytest.raises(RevisionConflict):
        ingest(replace(hint, mask_derivation="reconciled_instances"))
    assert scene.cursor == original.cursor


def test_contact_check_rejects_legacy_service_free_motion_success(monkeypatch):
    from evidencescene.protocol.errors import ServiceTransportError

    scene = SceneClient.in_process(SceneService()).open_scene("legacy_contact")
    cursor = scene.cursor.to_dict()
    def legacy_query(scene_id, action, payload, **inputs):
        assert action == "verify" and payload["expect_contact"] is True
        return {"kind": "contact", "cursor": cursor, "passed": True, "status": "consistent_free_motion"}
    monkeypatch.setattr(scene.queries._transport, "query", legacy_query)
    with pytest.raises(ServiceTransportError, match="contact expectation"):
        scene.queries.verify(ContactCheck(contact={}, expect_contact=True))


@pytest.mark.parametrize("transport", ["local", "http", "shm"])
def test_observation_batch_roundtrip_and_scene_lifecycle(transport, request):
    from dataclasses import replace
    from evidencescene import FrameObservation, RobotObservation, RobotSpec, Scene, SceneResetParams
    from evidencescene.protocol.frame_wire import WireFrame
    from evidencescene.protocol.observations import parse_observation
    from evidencescene.protocol.receipts import ReceptacleReceipt, SnapshotReceipt
    from evidencescene.protocol.requests import ReceptacleSpec

    service = SceneService()
    if transport == "local":
        client = SceneClient.in_process(service)
        request.addfinalizer(service.shutdown)
    else:
        server = SceneHTTPServer(service, host="127.0.0.1", port=0)
        server.start_background()
        request.addfinalizer(server.stop)
        client = SceneClient.connect(server.url, use_shm=transport == "shm")
    request.addfinalizer(client.close)
    handle = client.open_scene("observation_batch")
    scene = Scene(handle)
    scene.configure(RobotSpec("arm"))
    registered = scene.configure(ReceptacleSpec("bin", bounds_xy_m=(-.1, .1, -.1, .1), floor_z_m=0, rim_z_m=.1))
    assert isinstance(registered, ReceptacleReceipt)
    camera = WireFrame.from_frame(_overhead_frame(38, observation_ns=100))
    depth = camera.depth_m.copy()
    depth[0, :3] = [np.nan, np.inf, -np.inf]
    camera = replace(camera, depth_m=depth, robot_surface_masks={("arm", "tool"): np.zeros_like(depth, dtype=bool)})
    frame = FrameObservation(camera)
    restored = parse_observation(json.loads(json.dumps(frame.to_payload(), allow_nan=False)))
    np.testing.assert_equal(restored.frame.depth_m, depth)
    np.testing.assert_equal(restored.frame.robot_surface_masks["arm", "tool"], camera.robot_surface_masks["arm", "tool"])
    reading = RobotObservation(RobotState("arm", clock_id="cam", timestamp_ns=100))
    assert parse_observation(json.loads(json.dumps(reading.to_payload()))) == reading
    before = scene.cursor
    with pytest.raises(InvalidRequestError):
        scene.observe([frame, reading, reading])
    assert scene.cursor == before
    with pytest.raises(ValueError, match="sensor clock"):
        replace(frame, clock_id="another-clock")
    committed = scene.observe([frame, reading], transaction_id="publish")
    assert scene.observe([frame, reading], transaction_id="publish") == committed
    with pytest.raises(RevisionConflict):
        scene.observe([replace(frame, source_id="second-producer"), reading], transaction_id="publish")
    assert committed.frame_count == committed.robot_reading_count == 1
    assert all(ref["clock_id"] == "cam" for ref in committed.observation_refs)
    snap = scene.snapshot(committed.cursor)
    assert isinstance(snap, SnapshotReceipt) and snap.cursor == committed.cursor
    tracking_frame = replace(frame.frame, observation_ns=101)
    tracking = scene.observe([FrameObservation(tracking_frame)], mode="track")
    assert tracking.cursor.revision > snap.cursor.revision and tracking.mode == "track"
    assert scene.snapshot(snap.cursor).cursor == snap.cursor
    reset = scene.reset(SceneResetParams(expected_cursor=tracking.cursor, reason="new_run", preserve_fixtures=False))
    assert reset.cursor.epoch > snap.cursor.epoch


@pytest.mark.parametrize("coords", [None, [], [1, 2], [1, 2, 3, 4], [0, float("nan"), 0]])
def test_roi_shape_error_survives_the_service_boundary(coords):
    from evidencescene.protocol.errors import InvalidRequestError
    from evidencescene.protocol.queries import ForegroundQuery, PrecisionFeatureQuery
    from evidencescene.protocol.requests import RoiChangeQuery

    service = SceneService()
    scene = SceneClient.in_process(service).open_scene("roi-validation")
    for spec, verb, field_name in (
        (RoiChangeQuery, "changes", "center_xyz_m"),
        (ForegroundQuery, "foreground", "roi_center_xyz_m"),
        (PrecisionFeatureQuery, "feature", "roi_center_xyz_m"),
    ):
        params = {field_name: coords, "radius_m": 0.01}
        with pytest.raises(InvalidRequestError, match=field_name):
            spec(**params)
        endpoint = "changes" if verb == "changes" else "measure_precision"
        payload = {"roi": params} if verb == "changes" else {"kind": verb, **params}
        with pytest.raises(InvalidRequestError, match="exactly 3 finite XYZ") as exc:
            service.dispatch_query(scene.scene_id, endpoint, payload)
        assert exc.value.code == "invalid_request" and exc.value.status_code == 400


def test_surface_components_partition_the_pinned_grid_and_name_membership_edges():
    from evidencescene.protocol.errors import RevisionConflict
    from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys
    from tests.failure_scenes import open_block_scene

    service, scene = open_block_scene()
    rt = service._scenes[scene.scene_id].runtime
    field, version = rt.resolve_clearance_field_for_cursor(scene.cursor)
    pinned = scene.cursor
    original = field._snapshots[version]
    grid = [(-3, -1, 0), (-2, 0, 1), (2, 0, 1)]
    for ordered in (grid, grid[::-1]):
        field._snapshots[version] = replace(
            original, entity_voxel_keys={"fragment": _pack_voxel_keys(np.array(ordered))}
        )
        result = scene.viewer.surface_target_view("fragment", include_voxel_components=True, at_cursor=pinned)
        data = result.data["voxel_components"]
        assert result.cursor == pinned and data["connectivity"] == 26
        assert [list(map(tuple, part["cells_ijk"])) for part in data["components"]] == [grid[:2], grid[2:]]
        assert data["relation_edges"] == [
            {"subject_id": part["component_id"], "object_id": "fragment", "relation": "voxel_component_of"}
            for part in data["components"]
        ]
        if ordered == grid:
            first = data
        else:
            assert data == first
    rt.store.commit_bundle(pinned, relation_edges=[])
    historical = scene.viewer.surface_target_view("fragment", include_voxel_components=True, at_cursor=pinned)
    assert historical.cursor == pinned and historical.data["voxel_components"] == first
    unknown = scene.viewer.surface_target_view("unobserved", include_voxel_components=True)
    assert unknown.data["voxel_components"]["status"] == "unknown"
    assert "voxel_components" not in scene.viewer.surface_target_view("fragment").data
    del field._snapshots[version]
    with pytest.raises(RevisionConflict, match="evicted"):
        scene.viewer.surface_target_view("fragment", include_voxel_components=True, at_cursor=pinned)
