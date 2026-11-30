"""Score complete DexYCB trajectories on original fitted annotations in a separate process."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from cache_dex_s0 import digest
from pack_dex_observations import CAMERAS, color_intrinsics
from qualify import polar_so3, score

# DexYCB's 1-based segmentation identifiers are positions in the publisher's class table.
MODELS = (
    "002_master_chef_can",
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "007_tuna_fish_can",
    "008_pudding_box",
    "009_gelatin_box",
    "010_potted_meat_can",
    "011_banana",
    "019_pitcher_base",
    "021_bleach_cleanser",
    "024_bowl",
    "025_mug",
    "035_power_drill",
    "036_wood_block",
    "037_scissors",
    "040_large_marker",
    "051_large_clamp",
    "052_extra_large_clamp",
    "061_foam_brick",
)


def image(archive, name, flags):
    data = archive.extractfile(name).read()
    result = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    if result is None:
        raise ValueError(f"could not decode {name}")
    return result


def verify_replay_sources(sdk_sources, control_sources, reused_native):
    changed = {name for name in sdk_sources.keys() | control_sources.keys()
               if sdk_sources.get(name) != control_sources.get(name)}
    # ae3443c adds only SDK weight/version reporting to the d9b5f47 replay.
    # Keep the exception directional and byte-pinned. A native archive digest
    # is verified before this function can authorize any difference.
    replay = "replay_dex_observations.py"
    if reused_native and (control_sources.get(replay), sdk_sources.get(replay)) == (
        "9c16184f5851027daaf483cc94d4c107a077c3a63b1a9913f699c66ef911a522",
        "60e5c08358e9b083f3f711e292b7e620f0167dcb718c4bc4ef79ab3c08f3019d",
    ):
        changed.discard(replay)
    sdk_only_changes = {"_bearing_range_support.py", "_bidirectional_surface.py", "_context_rgbd_flow.py",
                        "_gap_motion_hypotheses.py", "_observed_surface_comparison.py", "_oriented_surface_pairs.py", "_free_space_pose.py", "_measured_gauge_link.py",
                        "_metric_bootstrap.py", "_multiview_registration.py", "_grasp_submap.py", "_grasp_support.py",
                        "_grasp_surface.py", "_grasp_shape_consensus.py", "_measured_patch_gauge.py",
                        "_occluded_patch_link.py", "_rectilinear_pose.py", "_scene_motion_link.py",
                        "_surface_recovery.py", "_target_range_layers.py", "multiview_rgbd.py"}
    if changed and (not reused_native or not changed <= sdk_only_changes):
        raise ValueError(f"replay package changed outside the paired protocol: {sorted(changed)}")


def score_pair(action, calibration, camera, models, files, comparator, *, archived_native_sha256=None):
    if archived_native_sha256 is not None:
        if comparator != "bundletrack" or hashlib.sha256(files[1].read_bytes()).hexdigest() != archived_native_sha256:
            raise ValueError("native trajectory differs from the archived primary comparison")
    arms = ("sdk-cuda", comparator)
    runs = {
        k: json.loads(gzip.decompress(f.read_bytes()))
        for k, f in zip(arms, files, strict=True)
    }
    sdk = runs["sdk-cuda"]
    for key in (
        "target",
        "frames",
        "archive_sha256",
        "decoded_inputs_sha256",
        "host_boot_sha256",
    ):
        if sdk[key] is None or any(r[key] != sdk[key] for r in runs.values()):
            raise ValueError(f"incomplete or unpaired {key}")
    n = sdk["frames"]
    target = sdk["target"]
    if not 1 <= target <= len(MODELS):
        raise ValueError("invalid object ID")
    for name, run in runs.items():
        if (
            run["backend"] != name
            or len(run["poses"]) != n
            or len(run["update_ms"]) != n
        ):
            raise ValueError(f"incomplete or unexpected backend {name}")
    # Measure the entire registered stream, even when annotations are missing.
    runtime = {}
    for arm, run in runs.items():
        times = np.asarray(run["update_ms"], dtype=float)
        rss = run["peak_rss_kib"]
        if times.shape != (n,) or not np.all(np.isfinite(times)) or np.any(times < 0):
            raise ValueError(f"invalid update times for {arm}")
        if not isinstance(rss, int) or rss <= 0 or not n:
            raise ValueError(f"invalid worker resource receipt for {arm}")
        updates = times[1:]
        runtime[arm] = dict(
            initialization_ms=float(times[0]),
            postinitial_calls=len(updates),
            update_p50_ms=float(np.percentile(updates, 50)) if len(updates) else None,
            update_p95_ms=float(np.percentile(updates, 95)) if len(updates) else None,
            peak_rss_kib=rss,
        )
        if any("stream_elapsed_s" in r for r in runs.values()):
            from publication_comparison import stream_receipt
            runtime[arm].update(stream_receipt(run, n))
        if run.get("gpu_usage") is not None:
            usage = run["gpu_usage"]
            if arm == "sdk-cpu" or usage["gpu_samples"] < 1 or usage["sampled_gpu_peak_mib"] < 0:
                raise ValueError(f"invalid GPU sampling receipt for {arm}")
            runtime[arm].update(usage)
    implementations = {k: run.get("implementation") for k, run in runs.items()}
    if any(implementations.values()):
        for arm, impl in implementations.items():
            if (
                not impl
                or impl.get("backend") != arm
                or not impl.get("python_sources")
                or (
                    arm in ("bundletrack", "bundletrack-online")
                    and not impl.get("native", {}).get("build_binaries")
                )
            ):
                raise ValueError(f"incomplete implementation identity for {arm}")
        verify_replay_sources(implementations["sdk-cuda"]["python_sources"],
                              implementations[comparator]["python_sources"], archived_native_sha256 is not None)
    elif archived_native_sha256 is not None:
        raise ValueError("reusing a native trajectory requires the original implementation identities")
    if comparator in ("bundletrack", "bundletrack-online") and any(implementations.values()):
        if not sdk.get("gpu") or sdk["gpu"] != runs[comparator].get("gpu"):
            raise ValueError("GPU worker allocations differ")
    k = np.array(color_intrinsics(calibration, camera), dtype=np.float64)
    observations = hashlib.sha256(k.tobytes())
    truth = []
    with tarfile.open(action, "r:") as t:
        meta = yaml.safe_load(t.extractfile("meta.yml"))
        if n != meta["num_frames"] or camera not in meta["serials"]:
            raise ValueError("recording metadata mismatch")
        slot = meta["ycb_ids"].index(target)
        for i in range(n):
            stem = f"{i:06d}"

            rgb = cv2.cvtColor(
                image(t, f"{camera}/color_{stem}.jpg", cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            depth = image(
                t, f"{camera}/aligned_depth_to_color_{stem}.png", cv2.IMREAD_UNCHANGED
            )
            with np.load(
                io.BytesIO(t.extractfile(f"{camera}/labels_{stem}.npz").read()),
                allow_pickle=False,
            ) as label:
                mask = label["seg"] == target
                pose = label["pose_y"][slot]
            frame = hashlib.sha256(stem.encode())
            for array in (rgb, depth, mask):
                frame.update(array)
            observations.update(frame.digest())
            truth.append(
                np.vstack((pose, [0.0, 0.0, 0.0, 1.0])) if pose.any() else None
            )
    if observations.hexdigest() != sdk["decoded_inputs_sha256"]:
        raise ValueError(
            "worker observations differ from original RGB, depth, target masks or calibration"
        )
    model = models / MODELS[target - 1] / "points.xyz"
    vertices = np.loadtxt(model)
    keep = [i for i, ref in enumerate(truth) if ref is not None]
    result = dict(
        session=action.stem,
        runtime=runtime,
        action_sha256=digest(action),
        gpu=sdk.get("gpu"),
        implementation_sha256={
            k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
            if v
            else None
            for k, v in implementations.items()
        },
        camera=camera,
        target=target,
        grasp_target=meta["ycb_ids"][meta["ycb_grasp_ind"]] == target,
        frames=n,
        missing_reference=n - len(keep),
        annotated_after_initial=sum(i > 0 for i in keep),
        observation_sha256=observations.hexdigest(),
        host_boot_sha256=sdk["host_boot_sha256"],
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        trajectory_sha256={
            k: hashlib.sha256(f.read_bytes()).hexdigest()
            for k, f in zip(arms, files, strict=True)
        },
    )
    if truth[0] is None or len(keep) < 2:
        result["status"] = (
            "missing_initial_reference"
            if truth[0] is None
            else "no_postinitial_reference"
        )
        return result
    result["status"] = "scored"
    for name, run in runs.items():
        poses = [polar_so3(run["poses"][i]) for i in keep]
        result[name] = score(poses, [truth[i] for i in keep], vertices)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("camera", choices=CAMERAS)
    p.add_argument("models", type=Path)
    p.add_argument("sdk_trajectory", type=Path)
    p.add_argument("comparator_trajectory", type=Path)
    p.add_argument(
        "--comparator", choices=("bundletrack", "bundletrack-online", "sdk-cpu"), default="bundletrack"
    )
    a = p.parse_args()
    print(
        json.dumps(
            score_pair(
                a.action,
                a.calibration,
                a.camera,
                a.models,
                (a.sdk_trajectory, a.comparator_trajectory),
                a.comparator,
            ),
            indent=2,
            allow_nan=False,
        )
    )
