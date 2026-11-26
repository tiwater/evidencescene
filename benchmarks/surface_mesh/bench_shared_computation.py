"""Compare a shared scene and two independent pipelines under matched synchronous delivery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

from bench_recorded_publication import integrate, make_owner
from evidencescene.spatial_state import SceneStore


def consume(scene, role):
    surface = scene.surfaces["tabletop"]
    if role == "render":
        digest = hashlib.sha256(surface.vertices_m.astype("<f4").tobytes())
        digest.update(surface.triangles.tobytes())
        digest.update(surface.colors_rgb_u8.tobytes())
        return digest.hexdigest()
    return (scene.cursor.revision, surface.reference.owner_version, surface.ready,
            len(surface.vertices_m), len(surface.triangles), len(surface.evidence))


def run(samples, mode):
    receipt = Path(__file__).with_name("recorded-persistent-planar-v3-phase0.json")
    reference = json.loads(receipt.read_bytes())["rows"]
    paths = [samples / row["sample"] for row in reference]
    for path, row in zip(paths, reference, strict=True):
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["input_sha256"]:
            raise ValueError(f"Input mismatch at {path}")
    with np.load(paths[0]) as data:
        frame_id = str(data["coordinate_frame"])
    copies = 1 if mode == "shared" else 2
    pipelines = [(make_owner(), SceneStore(frame_id)) for _ in range(copies)]

    def publish(path, pipeline):
        owner, store = pipeline
        timestamp = integrate(owner, path)
        surface = owner.snapshot(reference_timestamp_ns=timestamp)
        return store.publish_surface(store.snapshot().cursor, "tabletop", surface,
                                     sensor_clock_id="recorded_teleop_0804")

    def deliver(path, pipeline, role):
        return consume(publish(path, pipeline), role)

    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        start_wall = time.perf_counter()
        start_cpu = time.process_time()
        for index, path in enumerate(paths, 1):
            start = time.perf_counter()
            if mode == "shared":
                scene = publish(path, pipelines[0])
                render = pool.submit(consume, scene, "render")
                machine = pool.submit(consume, scene, "machine")
            else:
                render = pool.submit(deliver, path, pipelines[0], "render")
                machine = pool.submit(deliver, path, pipelines[1], "machine")
            render_digest = render.result()
            metadata = machine.result()
            latency = 1000 * (time.perf_counter() - start)
            expected = reference[index - 1]["persistent"]
            if metadata[:5] != (index, expected["version"], expected["ready"],
                                expected["vertices"], expected["triangles"]):
                raise ValueError(f"Machine output mismatch at revision {index}")
            rows.append({"revision": index, "render_sha256": render_digest, "machine": metadata,
                         "both_readers_ms": latency})
        wall = time.perf_counter() - start_wall
        cpu = time.process_time() - start_cpu
    return {"mode": mode, "frames": len(paths), "decodes_and_integrations": len(paths) * copies,
            "compressed_input_bytes_requested": sum(path.stat().st_size for path in paths) * copies,
            "wall_s": wall, "process_cpu_s": cpu, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "both_readers_p95_ms": float(np.percentile([r["both_readers_ms"] for r in rows], 95)), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("mode", choices=("shared", "duplicated"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.samples, args.mode), indent=2) + "\n")
