"""Replay the online bearing recovery and ordinary SDK on the complete native-matched transfer panel."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np

from cache_dex_s0 import digest
from first_output_fallback import PC, raw, aggregate
from transfer_three_trackers import performance, wait_capacity

REVISION = "7df86a3e2871bb801e2aa998b76274adbb858a1f"
BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
WEIGHTS = "01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"
OUT = PC / "live-gap-bearings"


def run(cache, repo, weights):
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        != REVISION
        or digest(weights) != WEIGHTS
    ):
        raise ValueError("different worker or checkpoints")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "evidencescene", "benchmarks"],
        cwd=repo,
        check=True,
    )
    base = PC / "transfer-three-trackers"
    current = json.loads((base / "scores.json").read_bytes())
    matched = {r["stream"]: r for r in current["tracks"] if "native" in r}
    public = PC / "flow-gap-depth/measured/transfer-decisions.json.gz"
    scored = json.loads((public.parent / "transfer-scores.json").read_bytes())
    if digest(public) != scored["public_sha256"] or len(matched) != 30:
        raise ValueError("different gap replay or native roster")
    decisions = {
        r["stream"]: r["events"]
        for r in json.loads(gzip.decompress(public.read_bytes()))["tracks"]
    }
    expected_scores = {r["stream"]: r for r in scored["tracks"]}
    work = cache / "live-gap-bearings" / REVISION
    OUT.mkdir(exist_ok=True)
    records = []
    groups = {"off": [], "on": []}
    files = []
    script = repo / BENCH / "replay_dex_observations.py"
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVIDENCESCENE_")}
    env.update(PYTHONPATH=str(repo), OPENBLAS_NUM_THREADS="1")
    with tarfile.open(base / "matched-pure-trajectories.tar.gz") as archive:
        for name, row in matched.items():
            original = raw(archive, name, row["pure_sha256"])
            (source,) = (cache / "verified-range-transfer/inputs").glob(
                "*" + original["archive_sha256"] + ".zip"
            )
            expected = {
                e["frame"]: e for e in decisions[name] if e["result"] == "supplement"
            }
            arms = list(groups)
            if hashlib.sha256(name.encode()).digest()[0] % 2:
                arms.reverse()
            record = dict(
                stream=name,
                order=arms,
                additions=sorted(expected),
                subject=row["subject"],
                session=row["session"],
            )
            for arm in arms:
                path = work / arm / name
                if not path.exists():
                    wait_capacity()
                    settings = {
                        **env,
                        **(
                            {"EVIDENCESCENE_GAP_FLOW_WEIGHTS": str(weights)}
                            if arm == "on"
                            else {}
                        ),
                    }
                    subprocess.run(
                        [
                            sys.executable,
                            str(script),
                            str(source),
                            "sdk-cuda",
                            str(original["target"]),
                            str(path),
                        ],
                        cwd=repo,
                        env=settings,
                        check=True,
                    )
                result = json.loads(gzip.decompress(path.read_bytes()))
                if (
                    result["archive_sha256"] != original["archive_sha256"]
                    or result["decoded_inputs_sha256"]
                    != original["decoded_inputs_sha256"]
                    or result["implementation"].get("gap_flow_weights_sha256")
                    != (WEIGHTS if arm == "on" else None)
                ):
                    raise ValueError(f"unexpected input or arm at {name}")
                hashes = result["implementation"]["python_sources"]
                if hashes["replay_dex_observations.py"] != digest(script) or any(
                    hashes[p.name] != digest(p)
                    for p in (repo / "evidencescene/tracking").glob("*.py")
                ):
                    raise ValueError("worker drift")
                if arm == "on":
                    emitted = {
                        r["frame"]: r["gap"]["source_frame"]
                        for r in result.get("pose_checks", [])
                        if "gap" in r
                    }
                    if emitted != {i: e["source"] for i, e in expected.items()}:
                        raise ValueError(
                            f"different accepted evidence {name}: {emitted} / {sorted(expected)}"
                        )
                for i, (actual, primary) in enumerate(
                    zip(result["poses"], original["poses"], strict=True)
                ):
                    desired = (
                        expected[i]["pose"]
                        if arm == "on" and i in expected
                        else primary
                    )
                    if actual != desired:
                        raise ValueError(f"pose differs at {name} {i} {arm}")
                groups[arm].append(result)
                files.append((path, arm + "/" + name))
                record[arm] = dict(
                    sha256=digest(path),
                    score=expected_scores[name]["after" if arm == "on" else "before"],
                )
            if any(
                groups["on"][-1][k] != groups["off"][-1][k]
                for k in ("gpu", "host_boot_sha256")
            ):
                raise ValueError("unmatched workers")
            records.append(record)
            print(len(records), name, flush=True)
    if len({(r["gpu"]["uuid"], r["host_boot_sha256"]) for r in groups["on"]}) != 1:
        raise ValueError("comparison crossed devices or boots")
    with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
        for path, name in files:
            ar.add(path, arcname=name)
    summary = {}
    for arm, runs in groups.items():
        stats = performance(runs)
        stats["cold_start_to_first_output_s_p50_p95"] = np.percentile(
            [r["cold_start_to_first_output_s"] for r in runs], [50, 95]
        ).tolist()
        stats["stream_elapsed_s"] = sum(r["stream_elapsed_s"] for r in runs)
        summary[arm] = stats
    gain = aggregate(
        [
            (
                r["subject"],
                r["session"],
                matched[r["stream"]]["native"],
                r["on"]["score"],
            )
            for r in records
        ]
    )
    evidence = dict(
        revision=REVISION,
        frozen_decisions_sha256=digest(public),
        gpu=groups["on"][0]["gpu"],
        boot=groups["on"][0]["host_boot_sha256"],
        performance=summary,
        native_comparison=gain,
        tracks=records,
    )
    (OUT / "scores.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "repo", "weights"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
