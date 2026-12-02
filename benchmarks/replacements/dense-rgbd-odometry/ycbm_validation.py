"""Prepare, replay, and independently score the preregistered YCB-M validation scenes."""

import argparse
import gzip
import hashlib
import json
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event
from time import perf_counter
import resource
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from registered_replay_backend import open_tracker

SPLIT = json.loads(
    (Path(__file__).parent / "receipts/ycbm-scene-split.json").read_text()
)
SCENES = SPLIT["partitions"]["validation"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def prepare(archives, work):
    inputs = {
        "realsense_r200.tar.gz": "910970d485b2981a1a243e984c600adc3775117ab81c2ebd385101bb6848778f",
        "realsense_r200_annotations.tar.gz": SPLIT["annotation_archive_sha256"],
    }
    for name, expected in inputs.items():
        path = archives / name
        if digest(path) != expected:
            raise ValueError(f"archive checksum mismatch for {name}")
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                parts = member.name.split("/")
                if (
                    len(parts) != 4
                    or parts[1] not in SCENES
                    or parts[2] != "trajectory"
                ):
                    continue
                filename = parts[3]
                if not member.isfile() or not re.fullmatch(
                    r"\d{6}\.(jpg|depth\.png|seg\.png|json)|_(camera|object)_settings\.json",
                    filename,
                ):
                    continue
                category = (
                    "truth" if re.fullmatch(r"\d{6}\.json", filename) else "inputs"
                )
                dest = work / category / parts[1] / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                raw = archive.extractfile(member).read()
                if filename == "_object_settings.json":
                    objects = json.loads(raw)["exported_objects"]
                    save(
                        dest,
                        {
                            "exported_objects": [
                                {
                                    key: obj[key]
                                    for key in ("class", "segmentation_class_id")
                                }
                                for obj in objects
                            ]
                        },
                    )
                elif filename == "_camera_settings.json":
                    intr = json.loads(raw)["camera_settings"][0]["intrinsic_settings"]
                    save(
                        dest,
                        {
                            "camera_settings": [
                                {
                                    "intrinsic_settings": {
                                        key: intr[key]
                                        for key in ("fx", "fy", "cx", "cy", "s")
                                        if key in intr
                                    }
                                }
                            ]
                        },
                    )
                else:
                    dest.write_bytes(raw)


def run(inputs, output, backend_name="sdk-cuda", scene_name=None, target=None, measure_resources=False):
    # Import the installed/frozen implementation selected by the caller. This
    # function receives only calibration, masks and registered RGB-D images.
    from evidencescene.primitives.bundletrack_live_input import (
        RegisteredBundleTrackInput,
    )

    cv2.setNumThreads(1)
    if scene_name is not None and scene_name not in SCENES:
        raise ValueError("scene outside the selected partition")
    native = backend_name in ("bundletrack", "bundletrack-online")
    if native and not (scene_name and target):
        raise ValueError("native replay requires one scene and target per process")
    for scene in [scene_name] if scene_name else SCENES:
        folder = inputs / scene
        intr = json.loads((folder / "_camera_settings.json").read_text())[
            "camera_settings"
        ][0]["intrinsic_settings"]
        k = np.array(
            [
                [intr["fx"], intr.get("s", 0), intr["cx"]],
                [0, intr["fy"], intr["cy"]],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        settings = json.loads((folder / "_object_settings.json").read_text())[
            "exported_objects"
        ]
        frames = SPLIT["frame_counts"][scene]
        if target:
            settings = [obj for obj in settings if obj["class"] == target]
            if len(settings) != 1:
                raise ValueError("target missing or ambiguous in scene")
        for obj in settings:
            name, index = obj["class"], obj["segmentation_class_id"]
            if not re.fullmatch(r"\d{3}_[a-zA-Z0-9_]+", name) or index == 0:
                raise ValueError(f"invalid label for {scene}")
            cv2.setRNGSeed(0)
            poses, recovered = [], []
            geometry_frames = []
            pose_checks = []
            stationary_frames = []
            first = None
            observed = hashlib.sha256(k.tobytes())
            measured = measure_resources or scene in SPLIT["partitions"]["reserved_test"]
            initial_geometry_evidence = None
            receipt = {}
            times = []
            with ExitStack() as stack:
                for i in range(frames):
                    stem = f"{i:06d}"
                    if measured and first is None:
                        packet_start = perf_counter()
                    with Image.open(folder / (stem + ".seg.png")) as img:
                        mask = np.asarray(img) == index
                    if first is None and not mask.any():
                        poses.append(None)
                        continue
                    if first is None:
                        first = i
                        if measured:
                            stream_start = packet_start
                            from replay_dex_observations import implementation, sample_worker_gpu
                            if (backend_name != "sdk-cuda" and not native) or not target:
                                raise ValueError("reserved replay requires an isolated GPU target")
                            stop = Event()
                            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
                            monitor = pool.submit(sample_worker_gpu, stop)
                            stack.callback(stop.set)
                        tracker = open_tracker(stack, backend_name)
                    with Image.open(folder / (stem + ".jpg")) as img:
                        rgb = np.asarray(img.convert("RGB"))
                    with Image.open(folder / (stem + ".depth.png")) as img:
                        depth = np.rint(np.asarray(img, dtype=np.float64) / 10).astype(
                            np.uint16
                        )
                    ts = 1_000_000_000 + i * 33_333_333
                    evidence = hashlib.sha256()
                    for part in (rgb, depth, mask):
                        evidence.update(part)
                    frame = RegisteredBundleTrackInput(
                        ("ycbm", 0, "r200", scene, "color", "rgbd", name),
                        ts,
                        ts,
                        rgb,
                        depth,
                        mask,
                        k,
                        evidence.hexdigest(),
                    )
                    observed.update(i.to_bytes(8, "big"))
                    observed.update(evidence.digest())
                    started = perf_counter()
                    row = tracker.track_registered(frame)
                    if measured:
                        times.append((perf_counter() - started) * 1000)
                    temporal = row.get("temporal_motion_evidence")
                    metric_link = row.get("metric_link_evidence")
                    if temporal or (metric_link and metric_link.get("target_hash") == frame.evidence_hash):
                        pose_checks.append(dict(frame=i, temporal=temporal, metric_link=metric_link))
                    if row.get("stationary_evidence"):
                        stationary_frames.append(i)
                    pose = row["camera_from_object"]
                    if native and pose is not None:
                        from suite_common import polar_so3

                        pose = polar_so3(pose)
                        pose = pose.tolist() if pose is not None else None
                    poses.append(pose)
                    if measured and i == first:
                        first_output = perf_counter()
                    if pose is not None and initial_geometry_evidence is None:
                        initial_geometry_evidence = row.get("initial_geometry_evidence")
                    if row.get("registration_method") == "depth_surface":
                        geometry_frames.append(i)
                    if row.get("registration_method") == "verified_backward_flow":
                        recovered.append(i)
                if measured and first is not None:
                    stream_end = perf_counter()
                    stop.set()
                    gpu, usage = monitor.result()
                    receipt = dict(gpu=gpu, gpu_usage=usage, update_ms=times,
                                   stream_elapsed_s=stream_end - stream_start,
                                   cold_start_to_first_output_s=first_output - stream_start,
                                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                   implementation=implementation(backend_name, tracker))
            dest = output / scene / (name + ".json.gz")
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = dict(
                scene=scene,
                object=name,
                first_visible=first,
                frames=frames,
                backend=backend_name,
                host_boot_sha256=(
                    digest(boot)
                    if (boot := Path("/proc/sys/kernel/random/boot_id")).is_file()
                    else None
                ),
                decoded_inputs_sha256=observed.hexdigest(),
                **({"initial_geometry_evidence": initial_geometry_evidence} if initial_geometry_evidence else {}),
                recovered=recovered,
                geometry_frames=geometry_frames,
                poses=poses,
                **({"pose_checks": pose_checks} if pose_checks else {}),
                **({"verified_stationary_frames": stationary_frames} if stationary_frames else {}),
                **receipt,
            )
            dest.write_bytes(
                gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0)
            )
            print(scene, name, first, flush=True)


def observation_identities(folder, frames):
    """Independently hash the original scene inputs for every registered target."""
    settings = json.loads((folder / "_object_settings.json").read_bytes())["exported_objects"]
    intr = json.loads((folder / "_camera_settings.json").read_bytes())["camera_settings"][0]["intrinsic_settings"]
    k = np.array([[intr["fx"], intr.get("s", 0), intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], np.float32)
    first = {o["class"]: None for o in settings}
    hashes = {name: hashlib.sha256(k.tobytes()) for name in first}
    for i in range(frames):
        with Image.open(folder / f"{i:06d}.seg.png") as img:
            seg = np.asarray(img)
        with Image.open(folder / f"{i:06d}.jpg") as img:
            prefix = hashlib.sha256(np.asarray(img.convert("RGB")))
        with Image.open(folder / f"{i:06d}.depth.png") as img:
            prefix.update(np.rint(np.asarray(img, dtype=float) / 10).astype(np.uint16))
        for obj in settings:
            name = obj["class"]
            mask = seg == obj["segmentation_class_id"]
            if first[name] is None:
                if not mask.any():
                    continue
                first[name] = i
            evidence = prefix.copy()
            evidence.update(mask)
            hashes[name].update(i.to_bytes(8, "big"))
            hashes[name].update(evidence.digest())
    return {name: (first[name], h.hexdigest()) for name, h in hashes.items()}


def score(work, archives, output):
    from qualify import polar_so3

    rows = []
    expected = {
        Path(scene) / (obj["class"] + ".json.gz")
        for scene in SCENES
        for obj in json.loads(
            (work / "inputs" / scene / "_object_settings.json").read_text()
        )["exported_objects"]
    }
    for arm in ("control", "candidate"):
        actual = {
            p.relative_to(output / arm) for p in (output / arm).glob("*/*.json.gz")
        }
        if actual != expected:
            raise ValueError(f"incomplete target receipts for {arm}")
    registered = {s: observation_identities(work / "inputs" / s, SPLIT["frame_counts"][s]) for s in SCENES}
    versions = {}
    with tarfile.open(archives / "ycb_models_aligned_cm.tar.gz") as tar:
        for path in sorted((output / "control").glob("*/*.json.gz")):
            rel = path.relative_to(output / "control")
            trial = output / "candidate" / rel
            a, b = [json.loads(gzip.decompress(p.read_bytes())) for p in (path, trial)]
            if any(
                a.get(k) != b.get(k)
                for k in (
                    "first_visible",
                    "frames",
                    "object",
                    "scene",
                    "decoded_inputs_sha256",
                )
            ):
                raise ValueError(f"unpaired observations or target metadata for {rel}")
            if (
                a["scene"] != rel.parent.name
                or rel.name != a["object"] + ".json.gz"
                or a["frames"] != SPLIT["frame_counts"][a["scene"]]
            ):
                raise ValueError(
                    f"trajectory does not match the registered target at {rel}"
                )
            if {a.get("backend"), b.get("backend")} & {"bundletrack", "bundletrack-online"}:
                if (
                    not a.get("decoded_inputs_sha256")
                    or not a.get("host_boot_sha256")
                    or a["host_boot_sha256"] != b.get("host_boot_sha256")
                ):
                    raise ValueError(
                        f"native comparison requires same-input, same-host receipts at {rel}"
                    )
            if len(a["poses"]) != a["frames"] or len(b["poses"]) != a["frames"]:
                raise ValueError("truncated pose trajectory")
            first, name, scene = a["first_visible"], a["object"], a["scene"]
            if a.get("decoded_inputs_sha256") and registered[scene][name] != (first, a["decoded_inputs_sha256"]):
                raise ValueError(f"original input or visibility mismatch at {rel}")
            if scene in SPLIT["partitions"]["reserved_test"]:
                if (a.get("backend"), b.get("backend")) != ("bundletrack", "sdk-cuda"):
                    raise ValueError(f"unexpected reserved test backends at {rel}")
                if not a.get("decoded_inputs_sha256"):
                    raise ValueError(f"missing reserved input digest at {rel}")
                if first is not None:
                    if not a.get("gpu", {}).get("uuid") or a["gpu"] != b.get("gpu"):
                        raise ValueError(f"GPU worker mismatch at {rel}")
                    for arm in (a,b):
                        backend = arm["backend"]
                        identity = arm["implementation"]
                        if identity["backend"] != backend or versions.setdefault(backend, identity) != identity:
                            raise ValueError(f"mixed implementations at {rel}")
                        timing = np.asarray(arm["update_ms"])
                        if (timing.shape != (arm["frames"]-first,) or not np.isfinite(timing).all()
                                or (timing < 0).any() or arm["gpu_usage"]["gpu_samples"] < 1):
                            raise ValueError(f"incomplete worker measurements at {rel}")
            row = dict(
                scene=scene,
                object=name,
                first_visible=first,
                frames=a["frames"],
                control_sha256=digest(path),
                candidate_sha256=digest(trial),
            )
            if (first is not None and (a.get("backend"), b.get("backend")) == ("bundletrack", "sdk-cuda")
                    and all(track.get("implementation") for track in (a, b))
                    and a.get("gpu") and a["gpu"] == b.get("gpu")):
                from frozen_pose_workers import identity_digest

                row["implementation_sha256"] = {
                    track["backend"]: identity_digest(track["implementation"]) for track in (a, b)
                }
                row["gpu"] = b["gpu"]
            if first is not None and scene in SPLIT["partitions"]["reserved_test"]:
                row["runtime"] = {}
                for key, arm in (("control", a), ("candidate", b)):
                    updates = arm["update_ms"][1:]
                    row["runtime"][key] = dict(
                        initialization_ms=arm["update_ms"][0], postinitial_calls=len(updates),
                        update_p50_ms=float(np.percentile(updates, 50)) if updates else None,
                        update_p95_ms=float(np.percentile(updates, 95)) if updates else None,
                        peak_rss_kib=arm["peak_rss_kib"], **arm["gpu_usage"],
                    )
            if first is not None and any("stream_elapsed_s" in run for run in (a,b)):
                from publication_comparison import stream_receipt
                for key, run in (("control", a), ("candidate", b)):
                    timings = row.setdefault("runtime", {}).setdefault(key, {})
                    timings.update(stream_receipt(run, run["frames"] - first))
            rows.append(row)
            if first is None:
                row["status"] = "never_visible"
                continue
            raw = tar.extractfile(
                f"ycb_models_aligned_cm/{name}/google_16k/textured.obj"
            ).read()
            row["model_sha256"] = hashlib.sha256(raw).hexdigest()
            vertices = (
                np.array(
                    [l.split()[1:4] for l in raw.splitlines() if l.startswith(b"v ")],
                    dtype=float,
                )
                / 100
            )
            truth = []
            for i in range(first, a["frames"]):
                labels = json.loads(
                    (work / "truth" / scene / f"{i:06d}.json").read_text()
                )["objects"]
                label = [o for o in labels if o["class"] == name]
                if len(label) > 1:
                    raise ValueError(f"ambiguous target {name}")
                if not label:
                    truth.append(None)
                    continue
                t = np.array(label[0]["pose_transform_permuted"], dtype=float).T.copy()
                t[:3, :3] = t[:3, :3] @ [[0, 0, 1], [1, 0, 0], [0, -1, 0]]
                t[:3, 3] /= 100
                truth.append(polar_so3(t))
            if truth[0] is None:
                row["status"] = "missing_initial_reference"
                continue
            inputs = work / "inputs" / scene
            stem = f"{first:06d}"
            labels = json.loads((inputs / "_object_settings.json").read_text())[
                "exported_objects"
            ]
            class_id = next(
                obj["segmentation_class_id"] for obj in labels if obj["class"] == name
            )
            with Image.open(inputs / (stem + ".seg.png")) as image:
                mask = np.asarray(image) == class_id
            with Image.open(inputs / (stem + ".depth.png")) as image:
                mm = np.rint(np.asarray(image, dtype=float) / 10)
            row["initial_mask_pixels"] = int(mask.sum())
            row["initial_positive_depth_pixels"] = int(
                np.count_nonzero(mask & (mm > 0))
            )
            row["missing_reference"] = sum(t is None for t in truth)
            row["recovered"] = b["recovered"]
            if b.get("geometry_frames"):
                row["geometry_frame_count"] = len(b["geometry_frames"])
            row["existing_pose_changes"] = sum(
                p != q
                for p, q in zip(a["poses"], b["poses"], strict=True)
                if p is not None
            )
            for key, arm in (("control", a), ("candidate", b)):
                poses = arm["poses"][first:]
                gauge = (
                    np.linalg.inv(poses[0]) @ truth[0] if poses[0] is not None else None
                )
                total = published = severe = 0
                contribution = 0.0
                for p, t in zip(poses[1:], truth[1:], strict=True):
                    if t is None:
                        continue
                    total += 1
                    if gauge is None or p is None:
                        continue
                    pred = p @ gauge
                    err = pred - t
                    add = np.linalg.norm(
                        vertices @ err[:3, :3].T + err[:3, 3], axis=1
                    ).mean()
                    contribution += max(0.0, 1 - add / 0.1)
                    published += 1
                    severe += int(np.trace(pred[:3, :3].T @ t[:3, :3]) < 1)
                row[key] = dict(
                    initialized=gauge is not None,
                    first_returned=next(
                        (i for i, p in enumerate(arm["poses"]) if p is not None), None
                    ),
                    raw_postinitial_returns=sum(p is not None for p in poses[1:]),
                    denominator=total,
                    published=published,
                    over90=severe,
                    auc=contribution / total if total else None,
                )
    save(output / "paired-score.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    for cmd, args in (
        ("prepare", ("archives", "work")),
        ("run", ("inputs", "output")),
        ("score", ("work", "archives", "output")),
    ):
        sub = subs.add_parser(cmd)
        if cmd == "run":
            sub.add_argument(
                "--backend",
                dest="backend_name",
                choices=("sdk-cpu", "sdk-cuda", "bundletrack", "bundletrack-online"),
                default="sdk-cuda",
            )
            sub.add_argument("--scene", dest="scene_name")
            sub.add_argument("--target")
            sub.add_argument("--measure-resources", action="store_true", help="Measure an isolated GPU target on a development group")
        for arg in args:
            sub.add_argument(arg, type=Path)
    partition = parser.add_mutually_exclusive_group()
    partition.add_argument("--reserved-test", action="store_true")
    partition.add_argument(
        "--development-group",
        choices=sorted(
            {
                re.sub(r"_[a-z]+$", "", scene)
                for scene in SPLIT["partitions"]["development"]
            }
        ),
        help="run a development scene group instead of the frozen validation scenes",
    )
    opts = vars(parser.parse_args())
    group = opts.pop("development_group")
    if opts.pop("reserved_test"):
        SCENES = SPLIT["partitions"]["reserved_test"]
    elif group:
        SCENES = [
            s
            for s in SPLIT["partitions"]["development"]
            if re.sub(r"_[a-z]+$", "", s) == group
        ]
    {"prepare": prepare, "run": run, "score": score}[opts.pop("cmd")](**opts)
