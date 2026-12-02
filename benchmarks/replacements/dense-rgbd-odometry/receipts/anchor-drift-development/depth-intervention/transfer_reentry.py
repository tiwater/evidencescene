"""Replay the primary re-entry experiment on the entire opened six-cohort DexYCB development roster."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
REVISION = "f07b53118baa34b7115317747314000af3af56b7"
COHORTS = {
    "-original": "dex-development-transfer",
    "": "dex-verified-transfer",
    "-grasps": "dex-sparse-origin",
    "-fresh": "dex-integrated-recovery",
    "-fifth": "dex-grasp-silhouette-transfer",
    "-sixth": "dex-planar-grasp-transfer",
}


def transfer(cache, work, revision=REVISION, tracks=()):
    sys.path.insert(0, str(HERE.parents[2]))
    from audit_local_sdk_identity import expected_sources

    @lru_cache(maxsize=2)
    def worker_sources(sdk):
        return expected_sources(
            HERE.parents[5], revision, sdk / BENCH / "replay_dex_observations.py"
        )

    jobs = []
    for cohort, folder in COHORTS.items():
        dev = cache / folder
        mode = "normal" if cohort == "-sixth" else "diagnostic"
        sdk = work / mode
        receipt = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + cohort)
        cases = {
            (c["session"], c["camera"]): c
            for c in json.loads((dev / "plan.json").read_bytes())
        }
        with tarfile.open(receipt / "candidate-tracks.tar.gz") as tf:
            for r in json.loads((receipt / "summary.json").read_bytes())["rows"]:
                sub, session, cam, obj = [
                    r[k] for k in ("subject", "session", "camera", "target")
                ]
                clip = cases[session, cam]
                if (
                    clip["subject"] != sub
                    or sub not in ("20200709-subject-01", "20200813-subject-02")
                    or obj not in clip["objects"]
                ):
                    raise ValueError("expected an opened observation and target")
                name = f"{sub}/{session}/{cam}/{obj}.json.gz"
                data = tf.extractfile(name).read()
                if (
                    hashlib.sha256(data).hexdigest()
                    != r["candidate"]["trajectory_sha256"]
                ):
                    raise ValueError("archived baseline digest mismatch")
                raw = json.loads(gzip.decompress(data))
                packet = dev / "inputs" / clip["filename"]
                if not packet.stem.endswith(raw["archive_sha256"]):
                    raise ValueError("observation identity mismatch")
                identity = raw["implementation"]
                sources = worker_sources(sdk)
                if (
                    sources["replay_dex_observations.py"]
                    != identity["python_sources"]["replay_dex_observations.py"]
                ):
                    raise ValueError(
                        "staged replay harness differs from the archived run"
                    )
                expected = {**identity, "python_sources": sources}
                jobs.append(
                    (
                        sdk,
                        name,
                        obj,
                        packet,
                        expected,
                        raw["decoded_inputs_sha256"],
                        raw["gpu"],
                    )
                )
    if len(jobs) != 202 or len({j[1] for j in jobs}) != len(jobs):
        raise ValueError("incomplete or duplicate development roster")
    print("202 opened object tracks admitted", flush=True)
    if tracks:
        selected = set(tracks)
        jobs = [j for j in jobs if j[1] in selected]
        if {j[1] for j in jobs} != selected:
            raise ValueError("requested track is outside the opened roster")
    for idx, (sdk, name, obj, packet, identity, decoded, gpu) in enumerate(jobs, 1):
        output = work / "trajectories" / name
        if not output.exists():
            env = dict(
                os.environ,
                PYTHONPATH=str(sdk)
                + os.pathsep
                + str(cache / "contact-landmarks/overlay"),
            )
            subprocess.run(
                [
                    sys.executable,
                    str(sdk / BENCH / "replay_dex_observations.py"),
                    str(packet),
                    "sdk-cuda",
                    str(obj),
                    str(output),
                ],
                cwd=sdk,
                env=env,
                check=True,
            )
        row = json.loads(gzip.decompress(output.read_bytes()))
        if (
            row["implementation"] != identity
            or row["decoded_inputs_sha256"] != decoded
            or row["gpu"] != gpu
            or row["target"] != obj
        ):
            raise ValueError(f"input, implementation or device mismatch for {name}")
        print(f"verified {idx}/{len(jobs)} {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--track", dest="tracks", action="append", default=[])
    args = parser.parse_args()
    transfer(**vars(args))
