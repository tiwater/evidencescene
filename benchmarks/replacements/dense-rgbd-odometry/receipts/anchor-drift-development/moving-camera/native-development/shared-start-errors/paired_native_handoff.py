"""Collect raw resource and accuracy evidence for the registered three-arm transfer."""

from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from initialization_handoff import composed
from initialization_transfer import OUT as TRANSFER, roster
from live_gauge_handoff import SDK
from live_initialization import ALTERNATE, BENCH, PC, digest, raw
from transfer_three_trackers import wait_capacity

OUT = PC / "paired-native-handoff"
MODES = ("bundletrack", "bundletrack-online", "handoff")


def collect(cache, repo, alternate, native_python):
    for root, sha in ((repo, SDK), (alternate, ALTERNATE)):
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            != sha
        ):
            raise ValueError("wrong SDK checkout")
        subprocess.run(
            ["git", "diff", "--exit-code", "HEAD", "--", "benchmarks", "evidencescene"],
            cwd=root,
            check=True,
        )
    data, rows = roster(cache, repo)
    index = json.loads((TRANSFER / "manifest.json").read_bytes())["tracks"]
    if [{k: r[k] for k in rows[0]} for r in index] != rows:
        raise ValueError("different enrollment")
    bench = repo / BENCH
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(repo), str(bench), str(cache / "contact-landmarks/overlay"))
        ),
        OPENBLAS_NUM_THREADS="1",
    )
    native_env = {**env, "PYTHONPATH": os.pathsep.join((str(repo), str(bench)))}
    work = cache / "paired-native-handoff" / SDK
    native_lock = json.loads((PC / "transfer-three-trackers/scores.json").read_bytes())[
        "native_identity"
    ]
    online_lock = deepcopy(native_lock)
    # Output mode selects these three existing settings in the pinned runner.
    online_lock["tracking_config"]["SPDLOG"] = 0
    online_lock["tracking_config"]["bundle"]["window_size"] = 3
    online_lock["tracking_config"]["keyframe"]["min_interval"] = 4
    locks = {"bundletrack": native_lock, "bundletrack-online": online_lock}
    b = Path(__file__).resolve().parent
    folders = {}
    boot = set()
    records = []
    with tarfile.open(TRANSFER / "trajectories.tar.gz") as history:
        for r in index:
            s, o, first = r["scene"], r["object"], r["first"]
            entry = {k: r[k] for k in rows[0]}
            records.append(entry)
            if first is None:
                continue
            name = f"{s}/{o}.json.gz"
            a, h = [
                raw(history, r[key]["member"], r[key]["sha256"])
                for key in ("off", "on")
            ]
            expected = composed(a, h, r["handoff"])
            entry["order"] = sorted(
                MODES,
                key=lambda arm: hashlib.sha256((name + "/" + arm).encode()).digest(),
            )
            entry["returns"] = {}
            for mode in entry["order"]:
                member = f"{mode}/{name}"
                path = work / member
                if not path.exists():
                    wait_capacity()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                        tmp = Path(folder)
                        if mode == "handoff":
                            output = tmp / "sdk.json.gz"
                            cmd = [
                                sys.executable,
                                b / "measured_handoff_worker.py",
                                repo,
                                alternate,
                                data / "inputs",
                                s,
                                o,
                                str(first),
                                "original",
                                output,
                                "transfer",
                            ]
                        else:
                            output = tmp / name
                            cmd = [
                                native_python,
                                b / "native_transfer_worker.py",
                                data / "inputs",
                                tmp,
                                s,
                                o,
                                mode,
                            ]
                        with (tmp / "worker.log").open("w+") as log:
                            p = subprocess.run(
                                cmd,
                                cwd=repo,
                                env=env if mode == "handoff" else native_env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                            )
                            if p.returncode:
                                log.seek(0)
                                raise RuntimeError(log.read()[-1800:])
                        output.replace(path)
                d = json.loads(gzip.decompress(path.read_bytes()))
                if (
                    any(
                        d[k] != a[k]
                        for k in (
                            "scene",
                            "object",
                            "first_visible",
                            "frames",
                            "gpu",
                            "host_boot_sha256",
                            "decoded_inputs_sha256",
                        )
                    )
                    or len(d["poses"]) != r["frames"]
                ):
                    raise ValueError(f"different stream or device {member}")
                if mode == "handoff":
                    if (
                        d["poses"] != expected
                        or d["initialization_trial"]["choice"] != r["choice"]
                    ):
                        raise ValueError("handoff trajectory changed")
                elif (
                    d["backend"] != mode or d["implementation"]["native"] != locks[mode]
                ):
                    raise ValueError(f"native identity mismatch {member}")
                if (
                    d["stream_elapsed_s"] <= 0
                    or d["gpu_usage"]["sampled_gpu_peak_mib"] <= 0
                    or len(d["update_ms"]) != r["frames"] - first
                ):
                    raise ValueError("incomplete performance measurement")
                boot.add((d["gpu"]["uuid"], d["host_boot_sha256"]))
                folders[member] = path
                entry["returns"][mode] = dict(member=member, sha256=digest(path))
                print(len(folders), member, flush=True)
    if len(boot) != 1 or len(folders) != 78:
        raise ValueError("incomplete comparison")
    OUT.mkdir(exist_ok=True)
    with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
        for n, p in folders.items():
            ar.add(p, arcname=n)
    (OUT / "manifest.json").write_text(
        json.dumps(
            dict(
                sdk=SDK,
                alternate=ALTERNATE,
                tracking_harness_sha256=digest(bench / "ycbm_validation.py"),
                native_identities=locks,
                tracks=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
