"""Export a registered DexYCB camera clip to a content-addressed observation-only ZIP."""

import argparse
import io
import json
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
import yaml

from cache_dex_s0 import CAMERAS, digest


def color_intrinsics(calibration, camera):
    with tarfile.open(calibration) as tar:
        name = f"calibration/intrinsics/{camera}_640x480.yml"
        # Some calibration files contain Python-specific tags in other fields.
        # BaseLoader reads scalars as strings without constructing tagged objects.
        intr = yaml.load(tar.extractfile(name), Loader=yaml.BaseLoader)["color"]
        k = [
            [float(intr["fx"]), 0.0, float(intr["ppx"])],
            [0.0, float(intr["fy"]), float(intr["ppy"])],
            [0.0, 0.0, 1.0],
        ]
    return k


def pack(action, calibration, camera, cache):
    cache.mkdir(parents=True, exist_ok=True)
    k = color_intrinsics(calibration, camera)
    with (
        tempfile.TemporaryDirectory(dir=cache) as tmp,
        tarfile.open(action, "r:") as tar,
    ):
        meta = yaml.safe_load(tar.extractfile("meta.yml"))
        frames = int(meta["num_frames"])
        ids = list(meta["ycb_ids"])
        if (
            camera not in meta["serials"]
            or frames < 1
            or len(set(ids)) != len(ids)
            or not all(type(i) is int and 1 <= i <= 21 for i in ids)
        ):
            raise ValueError("invalid camera clip metadata")
        target = Path(tmp) / "observations.zip"
        with ZipFile(target, "w") as output:
            info = dict(frames=frames, intrinsics=k, object_ids=ids)
            output.writestr(ZipInfo("camera.json"), json.dumps(info, allow_nan=False))
            for i in range(frames):
                stem = f"{i:06d}"
                for category, name in (
                    ("rgb", f"color_{stem}.jpg"),
                    ("depth", f"aligned_depth_to_color_{stem}.png"),
                ):
                    output.writestr(
                        ZipInfo(f"{category}/{stem}{Path(name).suffix}"),
                        tar.extractfile(f"{camera}/{name}").read(),
                    )
                raw = tar.extractfile(f"{camera}/labels_{stem}.npz").read()
                with np.load(io.BytesIO(raw), allow_pickle=False) as arr:
                    seg = arr["seg"]
                if seg.dtype != np.uint8 or seg.shape != (480, 640):
                    raise ValueError(f"unexpected segmentation grid on frame {i}")
                ok, encoded = cv2.imencode(".png", seg)
                if not ok:
                    raise ValueError(f"mask encoding failed on frame {i}")
                output.writestr(ZipInfo(f"seg/{stem}.png"), encoded.tobytes())
        sha = digest(target)
        dest = cache / f"{action.stem}-{camera}-{sha}.zip"
        if dest.is_file() and digest(dest) == sha:
            return dest
        target.replace(dest)
        return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action_tar", type=Path)
    parser.add_argument("calibration_tar", type=Path)
    parser.add_argument("camera", choices=CAMERAS)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(pack(args.action_tar, args.calibration_tar, args.camera, args.cache))
