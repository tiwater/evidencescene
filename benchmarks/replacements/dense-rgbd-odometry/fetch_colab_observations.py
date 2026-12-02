"""Restore a reference-mask recording from the publisher and verify its decoded inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

import cv2
import numpy as np

from qualify import YCB_SPEC_BY_ID, load_ycb_sequence_stems
from suite_common import hash_ycb_observation

ARCHIVE_ROOT = "https://archive.cs.rutgers.edu/archive/a/2020/pracsys/Bowen/iros2020/YCBInEOAT/"


def verify(folder, expected):
    k = np.loadtxt(folder / "cam_K.txt")
    digest = hashlib.sha256(k.tobytes())
    for stem in load_ycb_sequence_stems(folder):
        name = stem + ".png"
        rgb = cv2.cvtColor(cv2.imread(str(folder / "rgb" / name)), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(folder / "depth" / name), -1)
        mask = cv2.imread(str(folder / "gt_mask" / name), -1) > 0
        if mask.ndim == 3:
            mask = mask.any(axis=2)
        hash_ycb_observation(digest, stem, rgb, depth, mask)
    if digest.hexdigest() != expected:
        raise ValueError(f"Decoded observations differ from the registered inputs at {folder}")


def restore(sequence, root, expected):
    output = root / sequence
    if output.exists():
        verify(output, expected)
        return
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / sequence
        staging.mkdir()
        with urlopen(ARCHIVE_ROOT + sequence + ".tar.gz", timeout=90) as stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                for member in archive:
                    path = Path(member.name)
                    if not member.isfile() or ".." in path.parts:
                        continue
                    if path.parts[-2:] == (sequence, "cam_K.txt"):
                        target = staging / path.name
                    elif (path.parent.parent.name == sequence and
                          path.parent.name in {"rgb", "depth", "gt_mask"} and
                          path.suffix == ".png" and path.stem.isdigit()):
                        target = staging / path.parent.name / path.name
                    else:
                        continue
                    target.parent.mkdir(exist_ok=True)
                    with archive.extractfile(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        verify(staging, expected)
        staging.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence", choices=YCB_SPEC_BY_ID)
    p.add_argument("root", type=Path)
    p.add_argument("scorecard", type=Path, help="registered reference-mask score.json")
    args = p.parse_args()
    receipt = json.loads(args.scorecard.read_bytes())
    if receipt["sequence"] != args.sequence or receipt["masks"] != "reference":
        p.error("scorecard must describe this sequence with reference masks")
    restore(args.sequence, args.root, receipt["decoded_inputs_sha256"])
