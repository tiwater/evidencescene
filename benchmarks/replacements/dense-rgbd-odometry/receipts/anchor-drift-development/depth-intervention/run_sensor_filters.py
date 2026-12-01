"""Build and replay a depth filter from public observations alone on opened development recordings."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from background_returns import BackgroundReturns

CASES = (
    ("dex-grasp-silhouette-transfer", "20200813_154808", "836212060125", 17),
    ("dex-grasp-silhouette-transfer", "20200813_154808", "932122061900", 17),
    ("dex-planar-grasp-transfer", "20200813_154335", "932122062010", 15),
    ("dex-grasp-silhouette-transfer", "20200709_145837", "836212060125", 11),
)


def prepare(cache, work, tag):
    for folder, session, camera, target in CASES:
        (packet,) = (cache / folder / "inputs").glob(f"{session}-{camera}-*.zip")
        path = work / f"{session}-{camera}-{target}"
        path.mkdir(exist_ok=True, parents=True)
        tmp = path / (tag + ".tmp")
        if tag in ("rigid-extent", "verified-extent"):
            from rigid_extent import RigidExtent

            state = RigidExtent(verify_layer=tag == "verified-extent")
        else:
            state = BackgroundReturns()
        counts = []
        with ZipFile(packet) as src, ZipFile(tmp, "w") as output:
            for f in src.namelist():
                if not f.startswith("depth/"):
                    output.writestr(ZipInfo(f), src.read(f))
            camera_info = json.loads(src.read("camera.json"))
            k = np.array(camera_info["intrinsics"])
            for i in range(camera_info["frames"]):

                def decode(name):
                    return cv2.imdecode(np.frombuffer(src.read(name), np.uint8), -1)

                depth = decode(f"depth/{i:06d}.png")
                rgb = cv2.cvtColor(decode(f"rgb/{i:06d}.jpg"), cv2.COLOR_BGR2RGB)
                mask = decode(f"seg/{i:06d}.png") == target
                if tag == "background-filter":
                    reject = state.observe(rgb, depth, mask)
                    output_grid = depth.copy()
                    output_grid[reject] = 0
                elif tag in ("rigid-extent", "verified-extent"):
                    output_grid, _ = state.apply(depth, mask, k)
                else:
                    from bracketed_depth import complete

                    output_grid = complete(rgb, depth, mask)
                counts.append(int(np.count_nonzero(output_grid != depth)))
                ok, png = cv2.imencode(".png", output_grid)
                if not ok:
                    raise ValueError("could not encode filtered depth")
                output.writestr(ZipInfo(f"depth/{i:06d}.png"), png.tobytes())
        with tmp.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        file = path / (tag + "-" + checksum + ".zip")
        tmp.replace(file)
        (path / (tag + ".json")).write_text(
            json.dumps({"file": file.name, "changed_pixels": counts}, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--replay", type=Path, help="frozen SDK checkout")
    parser.add_argument(
        "--filter",
        choices=(
            "background-filter",
            "bracketed-depth",
            "rigid-extent",
            "verified-extent",
        ),
        required=True,
    )
    args = parser.parse_args()
    if args.replay is None:
        prepare(args.cache, args.work, args.filter)
    else:
        for _, session, camera, target in CASES:
            dest = args.work / f"{session}-{camera}-{target}"
            packet = json.loads((dest / (args.filter + ".json")).read_bytes())["file"]
            runner = (
                args.replay
                / "benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py"
            )
            subprocess.run(
                [
                    sys.executable,
                    str(runner),
                    str(dest / packet),
                    "sdk-cuda",
                    str(target),
                    str(dest / (args.filter + ".json.gz")),
                ],
                cwd=args.replay,
                check=True,
            )
