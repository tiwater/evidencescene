"""Time recorded RGB-D decode through two local consumers of the latest owner snapshot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import resource
import threading
import time

import numpy as np

from evidencescene.surface import (
    PersistentPlanarSurfaceConfig,
    PersistentPlanarSurfaceReconstructor,
    SurfaceMeshConfig,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-baseline", action="store_true",
                        help="Apply the Phase 0 local replay budgets to this run")
    parser.add_argument("--scene-store", action="store_true",
                        help="Publish each owner update into the shared v3 scene before both consumers read it")
    parser.add_argument("--profile-stages", action="store_true",
                        help="Record per-frame wall times and overlapping Python garbage collections")
    args = parser.parse_args()
    receipt = Path(__file__).with_name("recorded-persistent-planar-v3-phase0.json")
    expected = json.loads(receipt.read_text())
    frames = [(args.samples / row["sample"], row) for row in expected["rows"]]
    for path, row in frames:
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["input_sha256"]:
            raise ValueError(f"Input digest mismatch for {path.name}")
    config = PersistentPlanarSurfaceConfig(
        mesh=SurfaceMeshConfig(cell_size_m=.008, maximum_edge_m=.024,
                               maximum_plane_residual_m=.008, maximum_normal_step_m=.008,
                               minimum_support=80),
        min_observations_to_commit=2, pixel_step=2, max_retained_observations=64,
    )
    owner = PersistentPlanarSurfaceReconstructor(config=config)
    store = None
    if args.scene_store:
        from evidencescene.spatial_state import SceneStore
        with np.load(frames[0][0], allow_pickle=False) as first:
            store = SceneStore(str(first["coordinate_frame"]))
    changed = threading.Condition()
    latest = None
    finished = False

    def consume(mesh_reader):
        previous = 0
        latency_ms = []
        while True:
            with changed:
                changed.wait_for(lambda: finished or (latest and latest[0] > previous))
                if latest is None or latest[0] == previous:
                    break
                previous, start, snap = latest
            # Both adapters read outside the publication lock. One packs render buffers,
            # the other checks versioned geometry metadata against the recorded receipt.
            row = frames[previous - 1][1]["persistent"]
            if store is not None:
                if snap.cursor.revision != previous:
                    raise ValueError(f"Unexpected scene revision at {previous}")
                snap = snap.surfaces["tabletop"]
                version = snap.reference.owner_version
            else:
                version = snap.version
            if mesh_reader:
                vertices = snap.vertices_m.astype(np.float32).tobytes()
                indices = snap.triangles.tobytes()
                if len(vertices) != 12 * row["vertices"] or len(indices) != 12 * row["triangles"]:
                    raise ValueError(f"Unexpected render buffer size at {previous}")
            elif (version, snap.ready) != (row["version"], row["ready"]):
                raise ValueError(f"Unexpected owner state at {previous}")
            latency_ms.append((time.perf_counter_ns() - start) / 1e6)
        return {"received": len(latency_ms), "last_frame": previous,
                "decode_to_read_p95_ms": float(np.percentile(latency_ms, 95))}

    writer_ms = []
    stages = []
    collections = []
    collection_starts = {}

    def record_collection(phase, info):
        now = time.perf_counter_ns()
        generation = info["generation"]
        if phase == "start":
            collection_starts[generation] = now
        elif generation in collection_starts:
            collections.append((collection_starts.pop(generation), now, generation))

    with ThreadPoolExecutor(max_workers=2) as pool:
        render = pool.submit(consume, True)
        machine = pool.submit(consume, False)
        if args.profile_stages:
            gc.callbacks.append(record_collection)
        try:
            for index, (path, _) in enumerate(frames, 1):
                start = time.perf_counter_ns()
                with np.load(path, allow_pickle=False) as data:
                    timestamp = int(data["timestamp_ns"])
                    update = owner.integrate_rgbd(
                        data["depth_m"], data["rgb_u8"], data["K"],
                        frame_from_camera=data["frame_from_camera"], plane_normal=data["plane_normal"],
                        plane_offset_m=float(data["plane_offset_m"]),
                        plane_support_count=int(data["plane_support_count"]),
                        plane_rmse_m=float(data["plane_rmse_m"]), timestamp_ns=timestamp,
                        coordinate_frame=str(data["coordinate_frame"]), camera_id=str(data["camera_id"]),
                        observation_id=str(data["observation_id"]),
                        exclude_mask=data.get("exclude_mask"),
                    )
                if not update.accepted:
                    raise ValueError(f"{path.name}: {update.reason}")
                if args.profile_stages:
                    integrated = time.perf_counter_ns()
                snap = owner.snapshot(reference_timestamp_ns=timestamp)
                if args.profile_stages:
                    materialized = time.perf_counter_ns()
                if store is not None:
                    snap = store.publish_surface(store.snapshot().cursor, "tabletop", snap,
                                                 sensor_clock_id="recorded_teleop_0804")
                if args.profile_stages:
                    published = time.perf_counter_ns()
                with changed:
                    latest = (index, start, snap)
                    changed.notify_all()
                end = time.perf_counter_ns()
                writer_ms.append((end - start) / 1e6)
                if args.profile_stages:
                    stages.append({"frame": index, "sample": path.name,
                                   "decode_and_integrate_ms": (integrated - start) / 1e6,
                                   "owner_snapshot_ms": (materialized - integrated) / 1e6,
                                   "scene_publish_ms": (published - materialized) / 1e6 if store is not None else None,
                                   "decode_to_publish_ms": writer_ms[-1],
                                   "gc_overlap_ms_by_generation": [
                                       sum(max(0, min(end, stop) - max(start, begin))
                                           for begin, stop, gen in collections if gen == g) / 1e6
                                       for g in range(3)]})
        finally:
            if args.profile_stages:
                gc.callbacks.remove(record_collection)
            with changed:
                finished = True
                changed.notify_all()
    report = {"frames": len(frames), "decode_to_publish_p95_ms": float(np.percentile(writer_ms, 95)),
              "render": render.result(), "machine": machine.result(),
              "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if args.profile_stages:
        report["stages"] = stages
    if store is not None:
        source = owner.snapshot(reference_timestamp_ns=timestamp)
        surface = store.snapshot().surfaces["tabletop"]
        for name in ("vertices_m", "triangles", "colors_rgb_u8"):
            np.testing.assert_array_equal(getattr(surface, name), getattr(source, name))
        if surface.evidence != tuple(source.contributing_observations):
            raise ValueError("Published surface observation provenance differs from the final owner snapshot")
        report["final_mesh_and_evidence_match"] = True
        report["publication_api"] = "SceneStore.publish_surface"
        report["last_scene_revision"] = store.snapshot().cursor.revision
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.check_baseline:
        baseline = Path(__file__).resolve().parents[2] / "docs/benchmarks/v3-recorded-publication.json"
        budgets = json.loads(baseline.read_text())["budgets"]
        if report["decode_to_publish_p95_ms"] > budgets["decode_to_publish_p95_ms"]:
            raise SystemExit("Writer exceeded the decode-to-publication p95 budget")
        if report["process_peak_rss_kib_linux"] > budgets["peak_rss_kib_linux"]:
            raise SystemExit("Process exceeded the peak RSS budget")
        for name in ("render", "machine"):
            reader = report[name]
            if reader["received"] != budgets["frames_per_reader"] or reader["last_frame"] != len(frames):
                raise SystemExit(f"{name} missed a recorded frame")
            if reader["decode_to_read_p95_ms"] > budgets["decode_to_read_p95_ms"]:
                raise SystemExit(f"{name} exceeded the decode-to-read p95 budget")


if __name__ == "__main__":
    main()
