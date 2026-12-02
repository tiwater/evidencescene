"""Collect and verify a matched GPU pair without access to reference poses or meshes."""

import argparse
import fcntl
import gzip
import json
import os
import re
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from frozen_pose_workers import ARMS, verify_raw


def checksum(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def audit_arm(clip, target, backend, row, lock):
    frames = clip["frames"]
    if (
        row["backend"] != backend
        or row["frames"] != frames
        or len(row["poses"]) != frames
        or target not in clip["targets"]
    ):
        raise ValueError("wrong target roster, backend or trajectory length")
    for field in ("decoded_inputs_sha256", "host_boot_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", row[field]):
            raise ValueError(f"missing {field}")
    if clip["dataset"] == "dex-s0":
        if row["target"] != target or row["archive_sha256"] != clip["sha256"]:
            raise ValueError("wrong DexYCB target or observation archive")
        first = 0
    elif clip["dataset"] == "ycb-m":
        first = clip["first_visible"][target]
        if (row["scene"], row["object"], row["first_visible"]) != (
            clip["session"],
            target,
            first,
        ):
            raise ValueError("moving-camera roster or first public mask mismatch")
        prefix = frames if first is None else first
        if any(p is not None for p in row["poses"][:prefix]):
            raise ValueError("pose before first public mask")
        if first is None:
            if any(k in row for k in ("gpu", "implementation", "update_ms")):
                raise ValueError(
                    "unexpected worker measurement for a never-visible object"
                )
            return
    else:
        raise ValueError("unknown dataset")
    verify_raw(lock, backend, row)
    if not row["gpu"]["uuid"]:
        raise ValueError("missing physical device")
    for pose in row["poses"]:
        if pose is not None and (
            len(pose) != 4
            or any(len(part) != 4 or not all(map(finite, part)) for part in pose)
        ):
            raise ValueError("invalid pose matrix")
    times = row["update_ms"]
    if len(times) != frames - first or any(not finite(t) or t < 0 for t in times):
        raise ValueError("incomplete per-update timing")
    stream, cold = row["stream_elapsed_s"], row["cold_start_to_first_output_s"]
    usage = row["gpu_usage"]
    if (
        not finite(stream)
        or not finite(cold)
        or not 0 < cold <= stream
        or sum(times) / 1000 > stream + 1e-6
        or any(
            type(v) is not int or v < 1
            for v in (
                usage["gpu_samples"],
                usage["sampled_gpu_peak_mib"],
                row["peak_rss_kib"],
            )
        )
    ):
        raise ValueError("incomplete stream or memory measurements")


def audit_blobs(clip, target, blobs, lock):
    rows = []
    for arm in ARMS:
        row = json.loads(gzip.decompress(blobs[arm]))
        audit_arm(clip, target, arm, row, lock)
        rows.append(row)
    a, b = rows
    if any(
        a.get(key) != b.get(key)
        for key in ("decoded_inputs_sha256", "host_boot_sha256", "gpu")
    ):
        raise ValueError("pair used different observations, GPU or VM boot")
    return {
        "packet": clip["sha256"],
        "target": target,
        "boot": a["host_boot_sha256"],
        "raw_sha256": {arm: sha256(blobs[arm]).hexdigest() for arm in ARMS},
    }


def verify_packet(path, clip, target, lock):
    with tarfile.open(path, "r:") as pair:
        expected = {"pair.json", *(arm + ".json.gz" for arm in ARMS)}
        if sorted(pair.getnames()) != sorted(expected) or not all(
            m.isfile() for m in pair.getmembers()
        ):
            raise ValueError("unexpected pair archive contents")
        blobs = {arm: pair.extractfile(arm + ".json.gz").read() for arm in ARMS}
        receipt = json.load(pair.extractfile("pair.json"))
    if audit_blobs(clip, target, blobs, lock) != receipt:
        raise ValueError("pair receipt or trajectory checksum mismatch")
    return receipt


@contextmanager
def attempt_directory(output, name):
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp)
        try:
            yield path
        except BaseException:
            failed = output / "failed"
            failed.mkdir(exist_ok=True)
            path.rename(failed / (name + "-" + path.name))
            raise


def collect(clip, target, inputs, sdk, output, lock):
    bench = sdk / "benchmarks/replacements/dense-rgbd-odometry"
    key = clip["sha256"]
    packet = inputs / Path(clip["file"]).name
    if checksum(packet) != key:
        raise ValueError("staged observation checksum mismatch")
    output.mkdir(parents=True, exist_ok=True)
    name = f"{key}-{target}.tar"
    dest = output / name
    with (output / (name + ".lock")).open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        if dest.exists():
            return verify_packet(dest, clip, target, lock)
        with attempt_directory(output, name) as work:
            if clip["dataset"] == "ycb-m":
                with tarfile.open(packet) as archive:
                    archive.extractall(work / "inputs", filter="data")
            blobs = {}
            # Counterbalance process order independently of content and outcome.
            alternate = sha256(name.encode()).digest()[0] % 2
            for arm in ARMS[:: (-1 if alternate else 1)]:
                path = work / (arm + ".json.gz")
                if clip["dataset"] == "dex-s0":
                    cmd = [
                        bench / "replay_dex_observations.py",
                        packet,
                        arm,
                        str(target),
                        path,
                    ]
                else:
                    cmd = [
                        bench / "ycbm_validation.py",
                        "--reserved-test",
                        "run",
                        work / "inputs",
                        work / arm,
                        "--backend",
                        arm,
                        "--scene",
                        clip["session"],
                        "--target",
                        target,
                    ]
                    path = work / arm / clip["session"] / (target + ".json.gz")
                env = os.environ.copy()
                if arm == "sdk-cuda" and (
                    overlay := env.get("ES_PUBLICATION_HAND_OVERLAY")
                ):
                    env["PYTHONPATH"] = env.get("PYTHONPATH", "") + os.pathsep + overlay
                    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = env[
                        "ES_PUBLICATION_EGL_VENDOR"
                    ]
                subprocess.run([sys.executable, *cmd], cwd=sdk, env=env, check=True)
                blobs[arm] = path.read_bytes()
                audit_arm(
                    clip, target, arm, json.loads(gzip.decompress(blobs[arm])), lock
                )
            receipt = audit_blobs(clip, target, blobs, lock)
            files = {arm + ".json.gz": blob for arm, blob in blobs.items()}
            files["pair.json"] = json.dumps(receipt, sort_keys=True).encode()
            staged = work / name
            with tarfile.open(staged, "w") as archive:
                for member, data in files.items():
                    info = tarfile.TarInfo(member)
                    info.size = len(data)
                    archive.addfile(info, BytesIO(data))
            verify_packet(staged, clip, target, lock)
            os.replace(staged, dest)
            return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "lock", "inputs", "sdk", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("packet_sha")
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args()
    plan = json.loads(gzip.decompress(args.plan.read_bytes()))
    (clip,) = (c for c in plan["clips"] if c["sha256"] == args.packet_sha)
    targets = (
        [t for t in clip["targets"] if str(t) in args.targets]
        if args.targets
        else clip["targets"]
    )
    if args.targets and len(targets) != len(args.targets):
        parser.error("unknown or duplicate target")
    lock = json.loads(args.lock.read_bytes())
    for target in targets:
        collect(clip, target, args.inputs, args.sdk, args.output, lock)
