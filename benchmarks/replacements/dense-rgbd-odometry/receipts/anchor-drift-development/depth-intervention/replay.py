"""Replay the frozen GPU tracker on original and counterfactual development observations."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from prepare import CASES, VARIANTS

SDK = "e88bf9c3c53f05f0616bd989955d21f869aa37ea"


def replay(cache, work, checkout, tags):
    commit = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    changed = subprocess.check_output(
        [
            "git",
            "-C",
            str(checkout),
            "status",
            "--porcelain",
            "--",
            "evidencescene",
            "benchmarks/replacements/dense-rgbd-odometry",
        ]
    )
    if commit != SDK or changed:
        raise ValueError("expected clean frozen tracker and replay code")
    for key in (
        "EVIDENCESCENE_BOOTSTRAP_MODEL",
        "EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS",
        "EVIDENCESCENE_GRASP_HAND_MODEL",
    ):
        if not Path(os.environ[key]).exists():
            raise ValueError(f"missing configured model {key}")
    runner = (
        checkout
        / "benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py"
    )
    for folder, session, camera, target, _ in CASES:
        dest = work / f"{session}-{camera}-{target}"
        plan = json.loads((dest / "plan.json").read_bytes())
        for tag in tags:
            path = (
                cache / folder / "inputs" / plan["original_packet"]
                if tag == "original"
                else dest / plan["variants"][tag]
            )
            result = dest / (tag + ".json.gz")
            subprocess.run(
                [
                    sys.executable,
                    str(runner),
                    str(path),
                    "sdk-cuda",
                    str(target),
                    str(result),
                ],
                cwd=checkout,
                check=True,
            )
            print(session, camera, target, tag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "work", "checkout"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--variant", choices=("original", *VARIANTS))
    args = parser.parse_args()
    replay(
        args.cache,
        args.work,
        args.checkout,
        [args.variant] if args.variant else ("original", *VARIANTS),
    )
