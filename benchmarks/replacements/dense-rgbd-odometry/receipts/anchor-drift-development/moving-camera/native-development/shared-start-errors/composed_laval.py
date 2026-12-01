"""Replay the paired Laval SAM2 streams with frozen backends and independently score Vicon."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import importlib
from importlib.machinery import ModuleSpec
import json
import os
from pathlib import Path
import resource
import sys
from threading import Event
from time import perf_counter
import types

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PC = HERE.parents[2] / "reachable-development/pure-sensor-comparison"
OUT = PC / "composed-laval"
SCENES = ("clock-hard", "clock-full", "cookiejar")
ARMS = ("combined", "bundletrack", "bundletrack-online")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def composed(stack, bundle):
    from evidencescene import tracking

    lock = json.loads((bundle / "lock.json").read_bytes())
    env = {
        k: os.environ.pop(k) for k in list(os.environ) if k.startswith("EVIDENCESCENE_")
    }
    weights = Path(env["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    assert sha(weights) == lock["assets"]["flow"]

    def alternate():
        model = Path(env["EVIDENCESCENE_BOOTSTRAP_MODEL"])
        assert (
            sha(Path(env["EVIDENCESCENE_GRASP_HAND_MODEL"])) == lock["assets"]["hand"]
        )
        for name in ("model.safetensors", "config.json", "preprocessor_config.json"):
            assert sha(model / name) == lock["assets"][name]
        os.environ.update(env)
        pkg = types.ModuleType("expanded_gap_worker")
        pkg.__path__ = [str(bundle / "alternate/evidencescene/tracking")]
        pkg.__spec__ = ModuleSpec(pkg.__name__, loader=None, is_package=True)
        sys.modules[pkg.__name__] = pkg
        cls = importlib.import_module(
            pkg.__name__ + ".multiview_rgbd"
        ).MultiviewRgbdBackend
        return cls(device="cuda")

    primary = tracking.MultiviewRgbdBackend(device="cuda")
    owner = tracking.InitializationFallbackBackend(
        primary, alternate, measured_handoff=True
    )
    tracker = tracking.MeasuredGapRecoveryBackend(owner, flow_weights=weights)
    stack.callback(tracker.close)
    return tracker


def collect(scene, arm, bundle, output):
    from suite_common import default_paths, open_laval_observations
    from registered_replay_backend import open_tracker
    from replay_dex_observations import implementation, sample_worker_gpu
    from evidencescene.primitives.bundletrack_live_input import (
        RegisteredBundleTrackInput,
    )
    import evidencescene.tracking

    expected = json.loads((HERE / "laval" / scene / "score.json").read_bytes())
    lock = json.loads((bundle / "lock.json").read_bytes())
    if arm == "combined":
        source = Path(evidencescene.tracking.__file__).resolve()
        if not source.is_relative_to(bundle / "primary"):
            raise ValueError("SDK imported from outside frozen bundle")
        for name, h in lock["files"].items():
            if sha(bundle / name) != h:
                raise ValueError(f"changed package file {name}")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    root = default_paths()["laval_root"] / scene
    evidence = []
    poses = []
    updates = []
    with ExitStack() as stack:
        stop = Event()
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        monitor = pool.submit(sample_worker_gpu, stop)
        stack.callback(stop.set)
        t0 = perf_counter()
        frames, k = open_laval_observations(root)
        digest = hashlib.sha256(k.tobytes())
        tracker = (
            composed(stack, bundle) if arm == "combined" else open_tracker(stack, arm)
        )
        for i, data in enumerate(frames):
            rgb, depth, mask = (data[v] for v in ("rgb", "depth_mm", "mask"))
            for v in (rgb, depth, mask):
                digest.update(v)
            ts = (i + 1) * 33_333_333
            obs = RegisteredBundleTrackInput(
                ("laval", scene, "cam", "obj0", "v1", "rgbd", "object0"),
                ts,
                ts,
                rgb,
                depth,
                mask,
                k,
                f"laval:{scene}:sam2:{i}",
                _take_ownership=True,
            )
            start = perf_counter()
            row = tracker.track_registered(obs)
            updates.append(1000 * (perf_counter() - start))
            poses.append(row["camera_from_object"])
            if i == 0:
                cold = perf_counter() - t0
            if arm == "combined":
                ev = {
                    key: row[key]
                    for key in ("gap_bearing_evidence", "initialization_handoff")
                    if row.get(key)
                }
                if i == 0:
                    ev["initialization_choice"] = row["initialization_choice"]
                if ev:
                    evidence.append(dict(frame=i, **ev))
        elapsed = perf_counter() - t0
        stop.set()
        gpu, usage = monitor.result()
        identity = implementation("sdk-cuda" if arm == "combined" else arm, tracker)
    if (
        digest.hexdigest() != expected["decoded_inputs_sha256"]
        or len(poses) != 1 + expected["candidate"]["denominator"]
    ):
        raise ValueError("different Laval input or frame count")
    if arm != "combined":
        native = json.loads((PC / "paired-native-handoff/manifest.json").read_bytes())[
            "native_identities"
        ]
        if identity["native"] != native[arm]:
            raise ValueError("different pinned native implementation")
    result = dict(
        scene=scene,
        arm=arm,
        frames=len(poses),
        poses=poses,
        update_ms=updates,
        stream_elapsed_s=elapsed,
        first_response_s=cold,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        host_boot_sha256=sha(Path("/proc/sys/kernel/random/boot_id")),
        gpu=gpu,
        gpu_usage=usage,
        decoded_inputs_sha256=digest.hexdigest(),
        implementation=identity,
        driver_sha256=sha(Path(__file__)),
        source_lock_sha256=sha(bundle / "lock.json") if arm == "combined" else None,
        evidence=evidence,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".partial")
    tmp.write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )
    tmp.replace(output)
    print(scene, arm, len(poses), round(len(poses) / elapsed, 2), flush=True)


def score():
    from audit_development_poses import independent_score
    from suite_common import (
        default_paths,
        load_laval_reference,
        polar_so3,
        sample_mesh_surface_points,
    )
    from qualify import score as suite_score

    result = {}
    boots = set()
    for scene in SCENES:
        runs = {}
        hist = json.loads((HERE / "laval" / scene / "score.json").read_bytes())
        n = hist["candidate"]["denominator"] + 1
        refs, mesh = load_laval_reference(default_paths()["laval_root"] / scene, n)
        if sha(mesh) != hist["model_sha256"]:
            raise ValueError("different labeled mesh")
        pts = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
        for arm in ARMS:
            path = OUT / scene / (arm + ".json.gz")
            failure = OUT / "failures" / (scene + "-" + arm + ".json")
            if failure.exists():
                info = json.loads(failure.read_bytes())
                if path.exists() or (info["scene"], info["arm"], info["reason"]) != (
                    scene,
                    arm,
                    "CUDA out of memory",
                ):
                    raise ValueError("ambiguous or mismatched failed worker receipt")
                runs[arm] = dict(failure=info)
                continue
            d = json.loads(gzip.decompress(path.read_bytes()))
            if (d["scene"], d["arm"], d["frames"], d["decoded_inputs_sha256"]) != (
                scene,
                arm,
                n,
                hist["decoded_inputs_sha256"],
            ):
                raise ValueError("invalid paired return")
            boots.add((d["gpu"]["uuid"], d["host_boot_sha256"]))
            poses = [polar_so3(v) if v is not None else None for v in d["poses"]]
            row = independent_score(poses, refs, pts)
            other = suite_score(poses, refs, pts)
            if any(abs(other[k] - v) > 1e-8 for k, v in row.items()):
                raise ValueError("Vicon scorers disagree")
            runs[arm] = dict(
                **row,
                sha256=sha(path),
                decoded_fps=n / d["stream_elapsed_s"],
                p50_p95_update_ms=np.percentile(d["update_ms"][1:], [50, 95]).tolist(),
                peak_gpu_mib=d["gpu_usage"]["sampled_gpu_peak_mib"],
                peak_rss_kib=d["peak_rss_kib"],
                first_response_s=d["first_response_s"],
            )
        old = HERE.parents[4] / "receipts/colab-laval-paired" / scene
        cloud = json.loads((old / "paired-score.json").read_bytes())["arms"][
            "bundletrack"
        ]
        raw = gzip.decompress((old / "bundletrack-poses.json.gz").read_bytes())
        records = json.loads(raw)
        if (
            len(records) != n
            or hashlib.sha256(raw).hexdigest() != cloud["resource"]["poses_sha256"]
            or cloud["resource"]["decoded_inputs_sha256"]
            != hist["decoded_inputs_sha256"]
            or cloud["model_sha256"] != sha(mesh)
            or [v["timestamp_ns"] for v in records]
            != [(i + 1) * 33_333_333 for i in range(n)]
        ):
            raise ValueError("archived native trajectory identity differs")
        old_score = independent_score(
            [
                polar_so3(v["pose"]) if v["status"] == "candidate" else None
                for v in records
            ],
            refs,
            pts,
        )
        if any(
            abs(val - cloud["trajectory"][k]) > 1e-8 for k, val in old_score.items()
        ):
            raise ValueError("archived native score differs from Vicon")
        result[scene] = dict(
            runs=runs,
            archived_t4_native=dict(**old_score, resource=cloud["resource"]),
            decoded_inputs_sha256=hist["decoded_inputs_sha256"],
            model_sha256=sha(mesh),
            vicon_sha256=sha(
                default_paths()["laval_root"] / scene / "sample/poses.npy"
            ),
        )
    if len(boots) != 1:
        raise ValueError("different physical GPU or boot")
    (OUT / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        score()
    else:
        scene, arm, bundle, dest = sys.argv[1:]
        if scene not in SCENES or arm not in ARMS:
            raise ValueError("unknown Laval trial")
        collect(scene, arm, Path(bundle).resolve(), Path(dest))
