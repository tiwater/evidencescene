"""Compare the same frozen SDK on two development environments and score the matched T4 baseline."""

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from summarize import BENCH, HERE

sys.path.insert(0, str(BENCH))
from audit_development_poses import independent_score
from cache_dex_s0 import digest
from frozen_pose_workers import verify_raw
from qualify import polar_so3, score
from score_dex_pair import MODELS, image

CLOUD = HERE.parent / "matched-t4/oriented-pair-search"


def read_archive(folder, stream, name):
    with tarfile.open(folder / "raw-trials.tar.gz") as tf:
        blob = tf.extractfile(f"{stream}/{name}.json.gz").read()
    record = json.loads((folder / "stream-results.json").read_bytes())["streams"][
        stream
    ]
    receipt = record[name] if folder == CLOUD else record["trials"][name]
    if hashlib.sha256(blob).hexdigest() != receipt.get(
        "raw_sha256", receipt.get("sha256")
    ):
        raise ValueError("raw trajectory differs from archived receipt")
    return blob


def native_only_errors(sdk, native, truth, mesh, sensor_counts):
    native_initial = polar_so3(native["poses"][0])
    initial_points = truth[0] @ np.vstack([mesh.T, np.ones(len(mesh))])
    results = []
    for i, ref in enumerate(truth):
        if (
            i == 0
            or ref is None
            or sdk["poses"][i] is not None
            or native["poses"][i] is None
        ):
            continue
        motion = polar_so3(native["poses"][i]) @ np.linalg.inv(native_initial)
        predicted_points = (motion @ initial_points)[:3]
        reference_points = ref[:3, :3] @ mesh.T + ref[:3, 3, None]
        error_mm = (
            1000 * np.linalg.norm(predicted_points - reference_points, axis=0).mean()
        )
        angle = motion[:3, :3] @ truth[0][:3, :3] @ ref[:3, :3].T
        error_deg = np.rad2deg(np.arccos(np.clip((np.trace(angle) - 1) / 2, -1, 1)))
        pixels, with_depth = sensor_counts[i]
        results.append(
            {
                "frame": i,
                "mask_pixels": pixels,
                "mask_pixels_with_depth": with_depth,
                "native_add_mm": error_mm,
                "native_rotation_deg": error_deg,
            }
        )
    return results


def compare(development):
    baseline = HERE.parent / "dex-development/matched-t4-grasp-silhouette-transfer"
    original = {
        (r["session"], r["camera"], r["target"]): r
        for r in json.loads((baseline / "rows.json").read_bytes())
    }
    native_lock = json.loads((baseline / "implementations.json").read_bytes())
    sdk_lock = json.loads((CLOUD / "candidate-workers.json").read_bytes())
    plan = {
        (r["session"], r["camera"]): r
        for r in json.loads((development / "plan.json").read_bytes())
    }
    streams = json.loads((CLOUD / "stream-results.json").read_bytes())["streams"]
    result = {}
    for stream in sorted(streams):
        session, camera, obj = stream.split("-")
        clip = plan[session, camera]
        if clip["subject"] not in ("20200709-subject-01", "20200813-subject-02"):
            raise ValueError("expected an opened development recording")
        target = int(obj)
        shard = development / "data" / clip["subject"] / (session + ".tar")
        blobs = {
            "sdk_5090": read_archive(HERE, stream, "control-1"),
            "sdk_t4": read_archive(CLOUD, stream, "candidate-1"),
            "native_t4": read_archive(CLOUD, stream, "native"),
        }
        rows = {k: json.loads(gzip.decompress(b)) for k, b in blobs.items()}
        local, cloud = rows["sdk_5090"], rows["sdk_t4"]
        for k in ("decoded_inputs_sha256", "archive_sha256", "frames", "target"):
            if local[k] != cloud[k]:
                raise ValueError(f"SDK inputs differ for {k}")
        sources = [r["implementation"]["python_sources"] for r in (local, cloud)]
        if {
            k
            for k in set(sources[0]) | set(sources[1])
            if sources[0].get(k) != sources[1].get(k)
        } != {"replay_dex_observations.py"}:
            raise ValueError("unexpected source difference")
        native = rows["native_t4"]
        verify_raw(native_lock, "bundletrack", native)
        verify_raw(sdk_lock, "sdk-cuda", cloud)
        if (
            native["gpu"] != cloud["gpu"]
            or native["host_boot_sha256"] != cloud["host_boot_sha256"]
        ):
            raise ValueError("T4 measurements from different devices or VM boots")
        prior = original[session, camera, target]
        model = development / "models" / MODELS[target - 1] / "points.xyz"
        if (
            prior["trajectory_sha256"]["bundletrack"]
            != hashlib.sha256(blobs["native_t4"]).hexdigest()
            or prior["observation_sha256"] != cloud["decoded_inputs_sha256"]
            or prior["action_sha256"] != digest(shard)
            or prior["model_sha256"] != digest(model)
        ):
            raise ValueError("original development comparison references differ")
        with tarfile.open(shard) as tf:
            metadata = yaml.safe_load(tf.extractfile("meta.yml"))
            slot = metadata["ycb_ids"].index(target)
            truth = []
            sensor_counts = []
            for i in range(clip["frames"]):
                with np.load(
                    io.BytesIO(tf.extractfile(f"{camera}/labels_{i:06d}.npz").read()),
                    allow_pickle=False,
                ) as labels:
                    pose = labels["pose_y"][slot]
                    mask = labels["seg"] == target
                depth = image(
                    tf,
                    f"{camera}/aligned_depth_to_color_{i:06d}.png",
                    cv2.IMREAD_UNCHANGED,
                )
                sensor_counts.append(
                    (int(mask.sum()), int(np.count_nonzero(mask & (depth > 0))))
                )
                truth.append(np.vstack([pose, [0, 0, 0, 1]]) if pose.any() else None)
        mesh = np.loadtxt(model)
        scores = {
            k: independent_score([polar_so3(p) for p in r["poses"]], truth, mesh)
            for k, r in rows.items()
        }
        keep = [i for i, ref in enumerate(truth) if ref is not None]
        for method, row in rows.items():
            expected = score(
                [polar_so3(row["poses"][i]) for i in keep],
                [truth[i] for i in keep],
                mesh,
            )
            for k, value in scores[method].items():
                if abs(value - expected[k]) > (1e-10 if k == "auc" else 0):
                    raise ValueError(
                        f"independent scoring disagreement for {method} {k}"
                    )
                if method == "native_t4" and abs(value - prior["bundletrack"][k]) > (
                    1e-10 if k == "auc" else 0
                ):
                    raise ValueError("native score differs from the original trial")
        result[stream] = {
            "decoded_inputs_sha256": local["decoded_inputs_sha256"],
            "scores": scores,
            "t4_native_only": native_only_errors(
                cloud, native, truth, mesh, sensor_counts
            ),
            "sdk_5090_only_frames": [
                i
                for i, (a, b) in enumerate(
                    zip(local["poses"], cloud["poses"], strict=True)
                )
                if a is not None and b is None
            ],
            "sdk_t4_only_frames": [
                i
                for i, (a, b) in enumerate(
                    zip(local["poses"], cloud["poses"], strict=True)
                )
                if b is not None and a is None
            ],
            "libraries": {
                k: r["implementation"]["libraries"]
                for k, r in rows.items()
                if k.startswith("sdk")
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.development), indent=2, allow_nan=False))
