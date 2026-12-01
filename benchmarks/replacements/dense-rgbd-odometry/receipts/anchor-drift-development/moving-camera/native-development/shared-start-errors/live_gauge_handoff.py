"""Verify the normal SDK handoff against frozen per-frame decisions and measure its resource cost."""

import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from initialization_handoff import composed
from live_initialization import (
    ALTERNATE,
    BENCH,
    DEV_SOURCES,
    OUT as FIRST,
    PC,
    digest,
    perf,
    raw,
)
from transfer_three_trackers import wait_capacity

SDK = "bb7fa69fdc479ff1b7d9d1a653aae9e45c0541c5"
OUT = PC / "live-measured-handoff"


def run(cache, repo, alternate):
    for root, sha in [(repo, SDK), (alternate, ALTERNATE)]:
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            != sha
        ):
            raise ValueError("wrong implementation")
        subprocess.run(
            ["git", "diff", "--exit-code", "HEAD", "--", "evidencescene", "benchmarks"],
            cwd=root,
            check=True,
        )
    worker = Path(__file__).with_name("measured_handoff_worker.py").resolve()
    work = cache / "live-measured-handoff" / SDK
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(repo), str(repo / BENCH), str(cache / "contact-landmarks/overlay"))
        ),
        OPENBLAS_NUM_THREADS="1",
    )
    results = []
    files = []
    performance = {}
    frozen = json.loads((FIRST / "handoff-decisions.json").read_bytes())["decisions"]
    for partition, source in (
        ("development", FIRST),
        ("transfer", PC / "initialization-natural-transfer"),
    ):
        meta = json.loads((source / "manifest.json").read_bytes())["tracks"]
        with tarfile.open(source / "trajectories.tar.gz") as ar:
            controls = set()
            for r in meta:
                if "on" not in r:
                    continue
                c = r.get("condition", "original")
                s = r["scene"]
                o = r["object"]
                first = r.get("first_visible", r.get("first"))
                primary = r["choice"]["selected"] == "primary"
                if primary and c in controls:
                    continue
                if primary:
                    controls.add(c)
                decision = (
                    frozen[f"{c}/{s}/{o}"]
                    if partition == "development"
                    else r["handoff"]
                )
                data = cache / "ag-r200-init/ycbm-data"
                if partition == "development":
                    (data,) = [
                        cache / k / "data"
                        for k in DEV_SOURCES
                        if (cache / k / "data/inputs" / s).is_dir()
                    ]
                a, b = [
                    raw(ar, r[arm]["member"], r[arm]["sha256"]) for arm in ("off", "on")
                ]
                expected = composed(a, b, decision)
                member = f"{partition}/{c}/{s}/{o}.json.gz"
                path = work / member
                if not path.exists():
                    wait_capacity()
                    subprocess.run(
                        [
                            sys.executable,
                            str(worker),
                            str(repo),
                            str(alternate),
                            str(data / "inputs"),
                            s,
                            o,
                            str(first),
                            c,
                            str(path),
                            partition,
                        ],
                        cwd=repo,
                        env=env,
                        check=True,
                    )
                d = json.loads(gzip.decompress(path.read_bytes()))
                if any(
                    d[k] != b[k]
                    for k in (
                        "scene",
                        "object",
                        "decoded_inputs_sha256",
                        "first_evidence_sha256",
                        "gpu",
                        "host_boot_sha256",
                        "first_visible",
                        "frames",
                    )
                ):
                    raise ValueError("different GPU, boot or registered observation")
                if d["initialization_trial"]["choice"] != r["choice"] or len(
                    d["poses"]
                ) != len(expected):
                    raise ValueError("incorrect initialization or truncation")
                for i, (x, y) in enumerate(zip(d["poses"], expected, strict=True)):
                    if x != y:
                        raise ValueError(f"live handoff differs on {member} frame {i}")
                code = d["implementation"]["python_sources"]
                if any(
                    code[p.name] != digest(p)
                    for p in (repo / "evidencescene/tracking").glob("*.py")
                ):
                    raise ValueError("unexpected SDK source")
                key = partition + "/" + c
                arms = performance.setdefault(
                    key, {"primary": [], "selector": [], "handoff": []}
                )
                for arm, v in (("primary", a), ("selector", b), ("handoff", d)):
                    arms[arm].append(v)
                files.append((path, member))
                results.append(
                    dict(
                        member=member,
                        sha256=digest(path),
                        selector_sha256=r["on"]["sha256"],
                        primary_sha256=r["off"]["sha256"],
                        switched=None if decision is None else decision["frame"],
                        frames=d["frames"],
                    )
                )
                print(len(results), member, flush=True)
    OUT.mkdir(exist_ok=True)
    with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
        for p, n in files:
            ar.add(p, arcname=n)
    summary = {
        k: {name: perf(v) for name, v in arms.items()}
        for k, arms in performance.items()
    }
    (OUT / "measurements.json").write_text(
        json.dumps(
            dict(sdk=SDK, alternate=ALTERNATE, tracks=results, performance=summary),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "repo", "alternate"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
