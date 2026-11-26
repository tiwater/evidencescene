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


def make_owner():
    config = PersistentPlanarSurfaceConfig(
        mesh=SurfaceMeshConfig(cell_size_m=.008, maximum_edge_m=.024,
                               maximum_plane_residual_m=.008, maximum_normal_step_m=.008,
                               minimum_support=80),
        min_observations_to_commit=2, pixel_step=2, max_retained_observations=64,
    )
    return PersistentPlanarSurfaceReconstructor(config=config)


def integrate(owner, path, cycle=0, period_ns=0):
    with np.load(path, allow_pickle=False) as data:
        timestamp = int(data["timestamp_ns"]) + cycle * period_ns
        observation = str(data["observation_id"])
        if cycle:
            observation = f"cycle-{cycle}/{observation}"
        update = owner.integrate_rgbd(
            data["depth_m"], data["rgb_u8"], data["K"],
            frame_from_camera=data["frame_from_camera"], plane_normal=data["plane_normal"],
            plane_offset_m=float(data["plane_offset_m"]),
            plane_support_count=int(data["plane_support_count"]),
            plane_rmse_m=float(data["plane_rmse_m"]), timestamp_ns=timestamp,
            coordinate_frame=str(data["coordinate_frame"]), camera_id=str(data["camera_id"]),
            observation_id=observation,
            exclude_mask=data.get("exclude_mask"),
        )
    if not update.accepted:
        raise ValueError(f"{path.name}: {update.reason}")
    return timestamp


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
    parser.add_argument("--cycles", type=int, default=1,
                        help="Repeat the capture with fresh observation IDs and monotonic timestamps")
    parser.add_argument("--rate-hz", type=float, help="Schedule frame starts against a monotonic clock")
    args = parser.parse_args()
    if args.rate_hz is not None and (not np.isfinite(args.rate_hz) or args.rate_hz <= 0):
        parser.error("Expected a positive finite frame rate")
    if args.cycles < 1 or (args.check_baseline and args.cycles != 1):
        parser.error("Expected positive cycles. Baseline budgets apply to a single capture.")
    receipt = Path(__file__).with_name("recorded-persistent-planar-v3-phase0.json")
    expected = json.loads(receipt.read_text())
    frames = [(args.samples / row["sample"], row) for row in expected["rows"]]
    for path, row in frames:
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["input_sha256"]:
            raise ValueError(f"Input digest mismatch for {path.name}")
    with np.load(frames[0][0]) as first, np.load(frames[-1][0]) as last:
        period_ns = int(last["timestamp_ns"]) - int(first["timestamp_ns"]) + 1
    owner = make_owner()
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
                previous, start, snap, expected_owner = latest
            # Both adapters read outside the publication lock. One packs render buffers,
            # the other checks versioned geometry metadata against the recorded receipt.
            row = expected_owner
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

    cycle_receipts = []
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

    start_lag_ms = []
    publish_deadline_misses = 0
    start_cpu = time.process_time()
    start_wall = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        render = pool.submit(consume, True)
        machine = pool.submit(consume, False)
        if args.profile_stages:
            gc.callbacks.append(record_collection)
        try:
            for offset in range(len(frames) * args.cycles):
                cycle, frame = divmod(offset, len(frames))
                index = offset + 1
                path, reference = frames[frame]
                if args.rate_hz is not None:
                    scheduled = start_wall + offset / args.rate_hz
                    delay = scheduled - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                start = time.perf_counter_ns()
                if args.rate_hz is not None:
                    start_lag_ms.append(max(0., (start / 1e9 - scheduled) * 1000))
                timestamp = integrate(owner, path, cycle, period_ns)
                if args.profile_stages:
                    integrated = time.perf_counter_ns()
                snap = owner.snapshot(reference_timestamp_ns=timestamp)
                expected_owner = reference["persistent"] if cycle == 0 else {
                    "vertices": len(snap.vertices_m), "triangles": len(snap.triangles),
                    "version": snap.version, "ready": snap.ready}
                if args.profile_stages:
                    materialized = time.perf_counter_ns()
                if store is not None:
                    snap = store.publish_surface(store.snapshot().cursor, "tabletop", snap,
                                                 sensor_clock_id="recorded_teleop_0804")
                if args.profile_stages:
                    published = time.perf_counter_ns()
                with changed:
                    latest = (index, start, snap, expected_owner)
                    changed.notify_all()
                end = time.perf_counter_ns()
                writer_ms.append((end - start) / 1e6)
                if args.rate_hz is not None:
                    publish_deadline_misses += end / 1e9 > scheduled + 1 / args.rate_hz
                if args.cycles > 1 and frame + 1 == len(frames):
                    status = Path("/proc/self/status").read_text().splitlines()
                    rss_kib = int(next(line for line in status if line.startswith("VmRSS:")).split()[1])
                    cycle_receipts.append({"cycle": cycle + 1, "rss_kib": rss_kib,
                                           "writer_p95_ms": float(np.percentile(writer_ms[-len(frames):], 95))})
                    if args.rate_hz is not None and (cycle + 1) % 20 == 0:
                        print(json.dumps(cycle_receipts[-1]), flush=True)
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
    wall_s = time.perf_counter() - start_wall
    cpu_s = time.process_time() - start_cpu
    report = {"frames": len(writer_ms), "wall_s": wall_s, "process_cpu_s": cpu_s,
              "frames_per_second": len(writer_ms) / wall_s, "decode_to_publish_p95_ms": float(np.percentile(writer_ms, 95)),
              "render": render.result(), "machine": machine.result(),
              "process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if args.rate_hz is not None:
        report["schedule"] = {
            "requested_hz": args.rate_hz, "frame_start_lag_p95_ms": float(np.percentile(start_lag_ms, 95)),
            "frame_start_lag_max_ms": max(start_lag_ms), "late_publications": publish_deadline_misses,
        }
    if args.cycles > 1:
        final = owner.snapshot(reference_timestamp_ns=timestamp)
        report.update(cycles=cycle_receipts, final_mesh_sha256={
            name: hashlib.sha256(getattr(final, name).tobytes()).hexdigest()
            for name in ("vertices_m", "triangles", "colors_rgb_u8")})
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
