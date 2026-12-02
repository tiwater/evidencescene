"""Replay every target in one DexYCB observation packet with resumable same-host pairs."""

import argparse
import fcntl
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from cache_dex_s0 import digest
from replay_dex_observations import implementation


def inspect_pair(folder, arms, packet_sha, target, frames, boot, sources):
    rows = []
    hashes = {}
    for arm in arms:
        path = folder / f"{arm}.json.gz"
        raw = path.read_bytes()
        r = json.loads(gzip.decompress(raw))
        if (
            r["backend"] != arm or r["archive_sha256"] != packet_sha
            or r["target"] != target or r["frames"] != frames
            or len(r["poses"]) != frames or len(r["update_ms"]) != frames
            or r["host_boot_sha256"] != boot or r["implementation"]["python_sources"] != sources
            or r["implementation"]["backend"] != arm
        ):
            raise ValueError(f"incorrect or incomplete replay {path}")
        rows.append(r)
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
    if rows[0]["decoded_inputs_sha256"] != rows[1]["decoded_inputs_sha256"]:
        raise ValueError("the two arms consumed different observations")
    gpu = rows[0]["gpu"]
    if not gpu or not gpu.get("uuid") or (arms[1] != "sdk-cpu" and gpu != rows[1]["gpu"]):
        raise ValueError("GPU identity mismatch in paired replay")
    return dict(boot=boot, gpu=gpu, trajectories=hashes)


def run(packet, cache, comparator):
    packet_sha = digest(packet)
    if not packet.stem.endswith("-" + packet_sha):
        raise ValueError("observation packet checksum mismatch")
    with ZipFile(packet) as archive:
        camera = json.loads(archive.read("camera.json"))
    arms = ("sdk-cuda", comparator)
    sources = implementation("sdk-cpu", None)["python_sources"]
    build = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    boot = digest(Path("/proc/sys/kernel/random/boot_id"))
    clip = cache / build / comparator / packet_sha
    clip.mkdir(parents=True, exist_ok=True)
    for target in camera["object_ids"]:
        folder = clip / str(target)
        folder.mkdir(exist_ok=True)
        with (folder / "replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            complete = folder / "pair.json"
            if complete.is_file():
                receipt = json.loads(complete.read_bytes())
                if not re.fullmatch(r"[a-f0-9]{64}", receipt["boot"]):
                    raise ValueError(f"invalid recorded VM boot at {complete}")
                actual = inspect_pair(folder / receipt["boot"], arms, packet_sha, target,
                                      camera["frames"], receipt["boot"], sources)
                if receipt != actual:
                    raise ValueError(f"completed pair checksum mismatch at {complete}")
                continue
            attempt = folder / boot
            attempt.mkdir(exist_ok=True)
            for arm in arms:
                trajectory = attempt / f"{arm}.json.gz"
                if trajectory.exists():
                    continue
                with (attempt / f"{arm}.log").open("ab") as log:
                    subprocess.run(
                        [sys.executable, "-X", "faulthandler", str(Path(__file__).with_name("replay_dex_observations.py")),
                         str(packet), arm, str(target), str(trajectory)],
                        stdout=log, stderr=subprocess.STDOUT, check=True,
                    )
            receipt = inspect_pair(attempt, arms, packet_sha, target, camera["frames"], boot, sources)
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                marker = Path(temp) / "pair.json"
                marker.write_text(json.dumps(receipt, indent=2) + "\n")
                marker.replace(complete)
            print("verified", packet.name, target, flush=True)
    return clip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--comparator", choices=("bundletrack", "bundletrack-online", "sdk-cpu"), default="bundletrack")
    args = parser.parse_args()
    print(run(args.packet, args.cache, args.comparator))
