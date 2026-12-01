"""Run the multi-frame bearing experiment using archived SDK history and public pixels."""

import argparse
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from temporal_landmarks import recover

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "depth-intervention"))
from transfer_reentry import COHORTS


def infer(cache, work, triangulate=False, published_grasps=False, recover_stream=recover):
    cv2.setNumThreads(1)
    output = []
    for suffix, folder in COHORTS.items():
        data = cache / folder
        refs = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        expected = {
            (r["subject"], r["session"], r["camera"], r["target"]): r["candidate"][
                "trajectory_sha256"
            ]
            for r in json.loads((refs / "summary.json").read_bytes())["rows"]
            if not published_grasps or r["grasped"]
        }
        with tarfile.open(refs / "candidate-tracks.tar.gz") as tf:
            for clip in json.loads((data / "plan.json").read_bytes()):
                subject, session, cam = (
                    clip[k] for k in ("subject", "session", "camera")
                )
                if subject not in ("20200709-subject-01", "20200813-subject-02"):
                    raise ValueError("requires opened development subject")
                packet = data / "inputs" / clip["filename"]
                digest = hashlib.sha256(packet.read_bytes()).hexdigest()
                source = work / "observations" / (packet.stem + ".json.gz")
                observations = json.loads(gzip.decompress(source.read_bytes()))
                if digest != observations["source_sha256"]:
                    raise ValueError("different pixel tracks")
                with ZipFile(packet) as z:
                    k = np.array(json.loads(z.read("camera.json"))["intrinsics"])
                for obj in clip["objects"]:
                    if (
                        published_grasps
                        and (subject, session, cam, obj) not in expected
                    ):
                        continue
                    name = f"{subject}/{session}/{cam}/{obj}.json.gz"
                    blob = tf.extractfile(name).read()
                    if hashlib.sha256(blob).hexdigest() != expected.pop(
                        (subject, session, cam, obj)
                    ):
                        raise ValueError("different archived history")
                    raw = json.loads(gzip.decompress(blob))
                    if raw["archive_sha256"] != digest:
                        raise ValueError("different registered input")
                    cv2.setRNGSeed(0)
                    gaps = recover_stream(
                        observations["tracks"][str(obj)],
                        raw["poses"],
                        k,
                        triangulate=triangulate,
                        published=published_grasps,
                    )
                    output.append(
                        {
                            "name": name,
                            "cohort": folder,
                            "input_sha256": digest,
                            "raw_sha256": hashlib.sha256(blob).hexdigest(),
                            ("forecasts" if published_grasps else "gaps"): gaps,
                        }
                    )
            if expected:
                raise ValueError("missing original SDK history")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--published-grasps", action="store_true")
    p.add_argument("--triangulate", action="store_true")
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    print(
        json.dumps(
            infer(**vars(p.parse_args())), allow_nan=False, separators=(",", ":")
        )
    )
