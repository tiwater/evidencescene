"""Evaluate a bidirectional measured-depth witness on accepted development poses."""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from evidencescene.tracking._reentry_free_space import count_rays
from prepare import CASES, sha


def analyze(cache, work):
    here = Path(__file__).resolve().parent
    stress = json.loads((here / "severe-origins.json").read_bytes())
    scores = json.loads((here / "results.json").read_bytes())["streams"]
    cv2.setNumThreads(1)
    result = []
    for folder, session, cam, obj, _ in CASES:
        name = f"{session}-{cam}-{obj}"
        path = work / name
        plan = json.loads((path / "plan.json").read_bytes())
        for tag in (
            "original",
            *(key.split("/")[1] for key in stress if key.split("/")[0] == name),
        ):
            trajectory = path / f"{tag}.json.gz"
            receipt = scores[name]["scores"][tag]
            if sha(trajectory) != receipt["trajectory_sha256"]:
                raise ValueError("trajectory differs from the independent pose audit")
            raw = json.loads(gzip.decompress(trajectory.read_bytes()))
            packet = (
                cache / folder / "inputs" / plan["original_packet"]
                if tag == "original"
                else path / plan["variants"][tag]
            )
            if sha(packet) != raw["archive_sha256"]:
                raise ValueError("incorrect replay observation")
            severe = {r["frame"] for r in receipt["severe_rotations"]}
            methods = {
                r["frame"]: (r.get("temporal") or {}).get("method")
                for r in raw.get("pose_checks", [])
            }
            origins = {}
            with ZipFile(packet) as archive:
                k = np.asarray(json.loads(archive.read("camera.json"))["intrinsics"])
                for i, pose in enumerate(raw["poses"]):
                    if pose is None:
                        continue

                    def read_image(kind, index=i):
                        data = archive.read(f"{kind}/{index:06d}.png")
                        return cv2.imdecode(
                            np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED
                        )

                    frame = SimpleNamespace(
                        intrinsics=k,
                        depth_mm=read_image("depth"),
                        mask=read_image("seg") == obj,
                    )
                    pose = np.asarray(pose)
                    comparisons = {}
                    for anchor, (j, previous, reference) in origins.items():
                        relative = pose @ np.linalg.inv(reference)
                        fw = count_rays(previous, frame, relative)
                        bw = count_rays(frame, previous, np.linalg.inv(relative))
                        comparisons[anchor] = {
                            "frame": j,
                            "forward": fw,
                            "reverse": bw,
                            "contradicted": all(
                                free >= 12 and free > support
                                for free, support in (fw, bw)
                            ),
                        }
                    result.append(
                        {
                            "stream": name,
                            "depth": tag,
                            "frame": i,
                            "severe": i in severe,
                            "method": methods.get(i),
                            "comparisons": comparisons,
                        }
                    )
                    origins.setdefault("first_published", (i, frame, pose))
                    origins["last_published"] = (i, frame, pose)
                    if methods.get(i) is None:
                        origins["last_without_temporal_method"] = (i, frame, pose)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    print(
        json.dumps(
            analyze(**vars(p.parse_args())), separators=(",", ":"), allow_nan=False
        )
    )
