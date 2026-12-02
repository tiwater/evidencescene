"""Check that a frozen target trajectory survives relabeling and truncation of future input."""

import argparse
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from cache_dex_s0 import digest


def variant(source, folder, old, new, frames):
    temp = folder / "input.zip"
    with ZipFile(source) as original, ZipFile(temp, "w") as result:
        meta = json.loads(original.read("camera.json"))
        if old not in meta["object_ids"] or not 1 <= frames <= meta["frames"]:
            raise ValueError("invalid registered target or prefix")
        if old != new and (new in meta["object_ids"] or not 1 <= new <= 21):
            raise ValueError("substitute target must be an unused object label")
        meta["frames"] = frames
        meta["object_ids"] = [new if x == old else x for x in meta["object_ids"]]
        result.writestr(ZipInfo("camera.json"), json.dumps(meta, allow_nan=False))
        for i in range(frames):
            for name in (f"rgb/{i:06d}.jpg", f"depth/{i:06d}.png", f"seg/{i:06d}.png"):
                data = original.read(name)
                if old != new and name.startswith("seg/"):
                    seg = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                    selected = seg == old
                    if np.any(seg == new):
                        raise ValueError("substitute label already present in pixel data")
                    seg[selected] = new
                    valid, encoded = cv2.imencode(".png", seg)
                    if not valid:
                        raise ValueError("could not encode relabeled mask")
                    recovered = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
                    if not np.array_equal(recovered == new, selected):
                        raise ValueError("selected mask differs after relabeling")
                    data = encoded.tobytes()
                result.writestr(ZipInfo(name), data)
    path = folder / ("anonymous-" + digest(temp) + ".zip")
    temp.replace(path)
    return path


def audit(original, original_return, runner, prefix, dest):
    source = json.loads(gzip.decompress(original_return.read_bytes()))
    if source["backend"] != "sdk-cuda" or digest(original) != source["archive_sha256"]:
        raise ValueError("input differs from the registered GPU run")
    with ZipFile(original) as file:
        meta = json.loads(file.read("camera.json"))
    if not 0 < prefix < meta["frames"] or meta["frames"] != source["frames"]:
        raise ValueError("select a proper prefix of the original stream")
    target = source["target"]
    alternative = next(i for i in range(1, 22) if i not in meta["object_ids"])
    dest.mkdir(exist_ok=True, parents=True)
    report = {"original_trajectory_sha256": digest(original_return), "original_archive_sha256": digest(original),
              "original_target": target, "checks": {}}
    for name, count, obj in (("relabeled", meta["frames"], alternative), ("prefix", prefix, target)):
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            archive = variant(original, Path(temp), target, obj, count)
            output = dest / (name + ".json.gz")
            subprocess.run([sys.executable, str(runner), str(archive), "sdk-cuda", str(obj), str(output)], check=True)
            replay = json.loads(gzip.decompress(output.read_bytes()))
            for key in ("implementation", "gpu", "host_boot_sha256"):
                if replay[key] != source[key]:
                    raise ValueError(f"{key} changed since the reference run")
            if replay["archive_sha256"] != digest(archive) or replay["target"] != obj or replay["frames"] != count:
                raise ValueError("replay did not cover the registered variant")
            if name == "relabeled" and replay["decoded_inputs_sha256"] != source["decoded_inputs_sha256"]:
                raise ValueError("relabeling changed the selected decoded input stream")
            same = replay["poses"] == source["poses"][:count]
            report["checks"][name] = dict(frames=count, target=obj, archive_sha256=digest(archive),
                                          trajectory_sha256=digest(output), identical_poses=same,
                                          published=sum(p is not None for p in replay["poses"]))
    (dest/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    if not all(row["identical_poses"] for row in report["checks"].values()):
        raise ValueError("replay changed a pose or publication decision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "original_return", "runner", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--prefix", required=True, type=int)
    args = parser.parse_args()
    audit(args.original, args.original_return, args.runner.resolve(), args.prefix, args.output)
