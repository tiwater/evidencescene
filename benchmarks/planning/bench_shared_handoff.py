"""Time a decoded two-camera publication and operator-to-agent target handoff.

Run with BLAS/OMP threads set to 1. Supply a saved baseline spatial_runtime.py
from the same SDK checkout (git show 2225aa8a:evidencescene/spatial_runtime.py).
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

from evidencescene import spatial_runtime
from evidencescene._accel import native_enabled

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.shared_object import EXAMPLE, load_capture


def summarize(samples):
    return {name: round(float(np.percentile(samples, pct)), 3)
            for name, pct in (("p50_ms", 50), ("p95_ms", 95))}


def measure(runtime, frames, options, t, index):
    start = perf_counter_ns()
    snap = runtime.ingest_rgbd_bundle(frames, **options, observation_ns=t)
    published = perf_counter_ns()
    view = runtime.surface_target_view("fixed_tabletop")
    i = index % len(view["points_m"])
    pick = runtime.select_surface_target(entity_id=view["entity_id"], point_index=i,
                                         expected_cursor=view["cursor"])
    clock = dict(reference_clock_id=snap["clock_id"], reference_ns=t)
    plan = runtime.assess_spatial_requirements(task_mode="selected_point", expected_cursor=pick["cursor"], **clock)
    check = runtime.revalidate_spatial_requirements(plan["assessment_id"], **clock)
    finished = perf_counter_ns()
    runtime.release_assessment(plan["assessment_id"])
    if check["decision"] != "target_available" or check["cursor"] != pick["cursor"]:
        raise RuntimeError("Could not revalidate the selected vertex")
    np.testing.assert_allclose(check["scene_point_m"], view["points_m"][i], atol=5.1e-6)
    # Compare the exact public geometry, colors, support, object pose and target on each paired trial.
    mesh = runtime.snapshot().surfaces["tabletop"]
    digest = hashlib.sha256()
    for array in (mesh.vertices_m, mesh.triangles, mesh.colors_rgb_u8,
                  runtime.surfels_payload()["surfels"], view["points_m"]):
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(json.dumps([snap["entities"]["red_cylinder"], check["scene_point_m"]], sort_keys=True).encode())
    return [(published-start)/1e6, (finished-published)/1e6, (finished-start)/1e6], digest.hexdigest()


def run(baseline_path, pairs):
    spec = importlib.util.spec_from_file_location("shared_handoff_baseline", baseline_path)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    frames, options, _ = load_capture(EXAMPLE / "rgbd.npz")
    first = options.pop("observation_ns")
    modules = {"baseline": baseline, "candidate": spatial_runtime}
    runtimes = {k: m.EvidenceSceneRuntime("sim_world") for k, m in modules.items()}
    samples = {k: [] for k in modules}
    digests = []
    for i in range(pairs + 4):
        checks = []
        order = list(modules) if i % 2 == 0 else list(reversed(modules))
        for key in order:
            times, digest = measure(runtimes[key], frames, options, first + i*66_666_667, i)
            checks.append(digest)
            if i >= 4:
                samples[key].append(times)
        if checks[0] != checks[1]:
            raise RuntimeError(f"Geometry or decision differed at pair {i}")
        if i >= 4:
            digests.append(checks[0])
    stages = ["ingest", "view_pick_assess_revalidate", "decoded_to_revalidation"]
    return {
        "protocol": "Alternating order, repeated decoded SO-101 capture, same advancing clock, one runtime per build, four warm-up pairs.",
        "pairs": pairs, "frame_shapes": [list(f.depth_m.shape) for f in frames],
        "capture_sha256": hashlib.sha256((EXAMPLE / "rgbd.npz").read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "native": native_enabled(),
        "cpu": next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                     if line.startswith('model name')), platform.machine()),
        "output_parity_sha256": hashlib.sha256(''.join(digests).encode()).hexdigest(),
        "results": {k: {"runtime_sha256": hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
                        "stages": {stage: summarize(np.asarray(samples[k])[:,j]) for j,stage in enumerate(stages)},
                        "samples_ms": np.round(samples[k], 4).tolist()} for k,m in modules.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--pairs", type=int, default=100)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    print(json.dumps(run(args.baseline, args.pairs), indent=2))
