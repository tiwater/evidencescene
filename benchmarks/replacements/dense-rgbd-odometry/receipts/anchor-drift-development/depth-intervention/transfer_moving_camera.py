"""Compare the two SDK implementations on opened moving-camera recordings."""

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from transfer_reentry import BENCH, REVISION

FROZEN = "e88bf9c3c53f05f0616bd989955d21f869aa37ea"
SCENES = ("003_009_036_040_052_061", "005_007_010_019_051")


def scene_group(scene):
    return re.sub(r"_[a-z]+$", "", scene)


def run(cache, work, baseline, candidate, archives, revision=REVISION,
        control_revision=FROZEN, dataset="prior-transfer", scenes=SCENES):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from audit_local_sdk_identity import expected_sources

    inputs = cache / dataset / "data/inputs"
    split = json.loads(
        (baseline / BENCH / "receipts/ycbm-scene-split.json").read_bytes()
    )
    if not set(scenes).issubset(split["partitions"]["development"]):
        raise ValueError("recordings must belong to the opened development partition")
    groups = sorted({scene_group(scene) for scene in scenes})
    expected = {s for s in split["partitions"]["development"] if scene_group(s) in groups}
    if len(scenes) != len(expected) or set(scenes) != expected:
        raise ValueError("include every registered recording in each selected scene group")
    expected_workers = {}
    checkout = {"control": baseline, "candidate": candidate}
    for arm, repo in checkout.items():
        expected = control_revision if arm == "control" else revision
        if (
            subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip()
            != expected
        ):
            raise ValueError("wrong comparison revision")
        if subprocess.check_output(
            [
                "git",
                "-C",
                str(repo),
                "status",
                "--porcelain",
                "--",
                "evidencescene",
                str(BENCH),
            ]
        ):
            raise ValueError("expected a clean replay checkout")
        expected_workers[arm] = expected_sources(
            repo, expected, repo / BENCH / "replay_dex_observations.py"
        )
    cases = []
    for scene in scenes:
        data = json.loads((inputs / scene / "_object_settings.json").read_bytes())[
            "exported_objects"
        ]
        group = scene_group(scene)
        root = work / "moving-camera" / group
        for obj in data:
            target = obj["class"]
            arms = ("control", "candidate")
            if hashlib.sha256(f"{scene}/{target}".encode()).digest()[0] % 2:
                arms = arms[::-1]
            rows = {}
            for arm in arms:
                repo = checkout[arm]
                out = root / arm
                file = out / scene / (target + ".json.gz")
                env = dict(
                    os.environ,
                    PYTHONPATH=str(repo)
                    + os.pathsep
                    + str(cache / "contact-landmarks/overlay"),
                )
                runner = repo / BENCH / "ycbm_validation.py"
                if not file.exists():
                    subprocess.run(
                        [
                            sys.executable,
                            str(runner),
                            "--development-group",
                            group,
                            "run",
                            str(inputs),
                            str(out),
                            "--scene",
                            scene,
                            "--target",
                            target,
                            "--backend",
                            "sdk-cuda",
                            "--measure-resources",
                        ],
                        env=env,
                        cwd=repo,
                        check=True,
                    )
                rows[arm] = json.loads(gzip.decompress(file.read_bytes()))
            old, new = rows["control"], rows["candidate"]
            for k in (
                "backend",
                "scene",
                "object",
                "first_visible",
                "frames",
                "decoded_inputs_sha256",
                "host_boot_sha256",
                "gpu",
            ):
                if new.get(k) != old.get(k):
                    raise ValueError(f"unpaired {k}")
            if old["first_visible"] is not None:
                sources = old["implementation"]["python_sources"]
                if sources != expected_workers["control"]:
                    raise ValueError("wrong frozen SDK code")
                if new["implementation"] != {
                    **old["implementation"],
                    "python_sources": expected_workers["candidate"],
                }:
                    raise ValueError("unexpected difference between SDK workers")
            print("paired", scene, target, flush=True)
    for group in groups:
        root = work / "moving-camera" / group
        subprocess.run(
            [
                sys.executable,
                str(baseline / BENCH / "ycbm_validation.py"),
                "--development-group",
                group,
                "score",
                str(inputs.parent),
                str(archives),
                str(root),
            ],
            cwd=baseline,
            env=dict(os.environ, PYTHONPATH=str(baseline)),
            check=True,
        )
        cases.extend(json.loads((root / "paired-score.json").read_bytes()))
    if len(cases) != 21 * len(scenes):
        raise ValueError("incomplete comparison")
    (work / "moving-camera/scores.json").write_text(
        json.dumps(cases, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "work", "baseline", "candidate", "archives"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--control-revision", default=FROZEN)
    parser.add_argument("--dataset", default="prior-transfer")
    parser.add_argument("--scenes", nargs="+", default=SCENES)
    run(**vars(parser.parse_args()))
