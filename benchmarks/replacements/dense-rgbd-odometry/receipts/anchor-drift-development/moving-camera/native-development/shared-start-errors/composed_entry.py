"""Run the packaged candidate on a registered Dex stream or an opened moving-camera target."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("dex", "moving"))
    p.add_argument("input", type=Path)
    p.add_argument("target")
    p.add_argument("output", type=Path)
    p.add_argument("--scene")
    p.add_argument("--flow", type=Path, required=True)
    p.add_argument("--hand", type=Path, required=True)
    p.add_argument("--depth-model", type=Path, required=True)
    args = p.parse_args()
    if (args.kind == "moving") != bool(args.scene):
        p.error("--scene is required exactly for moving-camera inputs")
    root = Path(__file__).resolve().parent
    lock = json.loads((root / "lock.json").read_bytes())
    for name, expected in lock["files"].items():
        if checksum(root / name) != expected:
            raise ValueError(f"different packaged source: {name}")
    paths = {
        "flow": args.flow,
        "hand": args.hand,
        **{
            n: args.depth_model / n
            for n in ("model.safetensors", "preprocessor_config.json", "config.json")
        },
    }
    for name, expected in lock["assets"].items():
        if checksum(paths[name]) != expected:
            raise ValueError(f"different pretrained asset: {name}")
    for key in list(os.environ):
        if key.startswith("EVIDENCESCENE_"):
            del os.environ[key]
    os.environ.update(
        EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS=str(args.flow.resolve()),
        EVIDENCESCENE_GRASP_HAND_MODEL=str(args.hand.resolve()),
        EVIDENCESCENE_BOOTSTRAP_MODEL=str(args.depth_model.resolve()),
    )
    repo = root / "primary"
    alternate = root / "alternate"
    bench = repo / "benchmarks/replacements/dense-rgbd-odometry"
    sys.path[:0] = [str(repo), str(bench), str(root)]
    script = root / (
        "combined_moving_worker.py" if args.scene else "combined_gap_worker.py"
    )
    sys.argv = [
        str(script),
        str(repo),
        str(alternate),
        str(args.input.resolve()),
        args.target,
        str(args.output.resolve()),
    ]
    if args.scene:
        sys.argv.append(args.scene)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
