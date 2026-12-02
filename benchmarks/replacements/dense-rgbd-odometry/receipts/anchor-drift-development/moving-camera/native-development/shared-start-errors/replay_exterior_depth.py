"""Replay an observation-only depth intervention on a fixed CUDA backend."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np

from exterior_depth_audit import sha
from replay_dex_observations import decode


def prepare(packet, selection, output):
    measured = json.loads(gzip.decompress(selection.read_bytes()))
    if sha(packet) != measured["archive_sha256"]:
        raise ValueError("wrong observation archive")
    with ZipFile(packet) as z, ZipFile(output, "w") as out:
        for entry in z.infolist():
            data = z.read(entry)
            if entry.filename.startswith("depth/"):
                i = int(Path(entry.filename).stem)
                record = measured["frames"][i]
                indices = record["coincident_indices"]
                if i != record["frame"] or len(indices) != record["coincident"]["count"]:
                    raise ValueError("different frame")
                if indices:
                    depth = decode(z, entry.filename, -1)
                    mask = decode(z, f"seg/{i:06d}.png", -1) == measured["target"]
                    if not np.all((mask & (depth > 0)).ravel()[indices]):
                        raise ValueError("modified pixel outside measured target")
                    depth.flat[indices] = 0
                    ok, buf = cv2.imencode(".png", depth)
                    if not ok:
                        raise ValueError("failed to encode depth")
                    data = buf.tobytes()
            out.writestr(entry, data)
    return measured["target"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("packet", "selection", "temporary_packet", "harness", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    target = prepare(args.packet, args.selection, args.temporary_packet)
    packet = args.temporary_packet.with_stem(args.temporary_packet.stem + "-" + sha(args.temporary_packet))
    args.temporary_packet.replace(packet)
    subprocess.run([sys.executable, str(args.harness), str(packet), "sdk-cuda",
                    str(target), str(args.output)], check=True)
