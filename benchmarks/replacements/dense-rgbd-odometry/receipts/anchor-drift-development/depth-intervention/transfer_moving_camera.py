"""Compare the two SDK implementations on opened moving-camera recordings."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from prepare import sha
from transfer_reentry import BENCH, REVISION

FROZEN = "e88bf9c3c53f05f0616bd989955d21f869aa37ea"
SCENES = ("003_009_036_040_052_061", "005_007_010_019_051")


def run(cache, work, baseline, candidate, archives):
    inputs = cache / "prior-transfer/data/inputs"
    split = json.loads(
        (baseline / BENCH / "receipts/ycbm-scene-split.json").read_bytes()
    )
    if not set(SCENES).issubset(split["partitions"]["development"]):
        raise ValueError("recordings must belong to the opened development partition")
    module = "evidencescene/tracking/multiview_rgbd.py"
    checkout = {"control": baseline, "candidate": candidate}
    for arm, repo in checkout.items():
        expected = FROZEN if arm == "control" else REVISION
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
    cases = []
    for scene in SCENES:
        data = json.loads((inputs / scene / "_object_settings.json").read_bytes())[
            "exported_objects"
        ]
        for obj in data:
            target = obj["class"]
            root = work / "moving-camera" / scene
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
                            scene,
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
                if sources["multiview_rgbd.py"] != sha(baseline / module):
                    raise ValueError("wrong frozen SDK code")
                sources = {**sources, "multiview_rgbd.py": sha(candidate / module)}
                if new["implementation"] != {
                    **old["implementation"],
                    "python_sources": sources,
                }:
                    raise ValueError("unexpected difference between SDK workers")
            print("paired", scene, target, flush=True)
        subprocess.run(
            [
                sys.executable,
                str(baseline / BENCH / "ycbm_validation.py"),
                "--development-group",
                scene,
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
    if len(cases) != 42:
        raise ValueError("incomplete comparison")
    (work / "moving-camera/scores.json").write_text(
        json.dumps(cases, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "work", "baseline", "candidate", "archives"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
