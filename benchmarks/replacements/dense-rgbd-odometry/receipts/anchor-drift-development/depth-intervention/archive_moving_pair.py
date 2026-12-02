"""Preserve both GPU trajectories and compare every output on opened moving-camera scenes."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from transfer_moving_camera import SCENES, scene_group


def audit(source, archive, expected_scenes=SCENES):
    rows = json.loads((source / "scores.json").read_bytes())
    pairs = {(r["scene"], r["object"]) for r in rows}
    if (
        len(pairs) != len(rows)
        or any(sum(s == scene for s, _ in pairs) != 21 for scene in expected_scenes)
        or len(rows) != 21 * len(expected_scenes)
    ):
        raise ValueError("expected complete registered development scenes")
    scenes = {}
    with (
        archive.open("xb") as output,
        gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as tar,
    ):
        for scene in expected_scenes:
            scores = [r for r in rows if r["scene"] == scene]
            visible = [r for r in scores if r["first_visible"] is not None]
            stats = {}
            for arm in ("control", "candidate"):
                stats[arm] = {
                    k: sum(r[arm][k] for r in visible)
                    for k in ("denominator", "published", "over90")
                }
                stats[arm]["mean_object_auc"] = sum(
                    r[arm]["auc"] for r in visible
                ) / len(visible)
            counts = dict(identical=0, both_missing=0, changed=0, added=0, removed=0)
            differences = []
            for r in scores:
                trajectories = []
                for arm in ("control", "candidate"):
                    name = f"{arm}/{scene}/{r['object']}.json.gz"
                    data = (source / scene_group(scene) / name).read_bytes()
                    if hashlib.sha256(data).hexdigest() != r[arm + "_sha256"]:
                        raise ValueError(
                            f"raw trajectory fingerprint mismatch for {name}"
                        )
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                    raw = json.loads(gzip.decompress(data))
                    if (raw["scene"], raw["object"], len(raw["poses"])) != (
                        scene,
                        r["object"],
                        r["frames"],
                    ):
                        raise ValueError("trajectory metadata mismatch")
                    trajectories.append(raw["poses"])
                for i, (a, b) in enumerate(zip(*trajectories, strict=True)):
                    if a is None:
                        key = "both_missing" if b is None else "added"
                    elif b is None:
                        key = "removed"
                    else:
                        key = (
                            "identical"
                            if np.asarray(a, dtype="<f8").tobytes()
                            == np.asarray(b, dtype="<f8").tobytes()
                            else "changed"
                        )
                    counts[key] += 1
                    if key in ("added", "removed", "changed"):
                        differences.append([r["object"], i, key])
            scenes[scene] = dict(
                visible=len(visible),
                slots=len(scores),
                metrics=stats,
                frames=counts,
                differences=differences,
            )
    return scenes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expected-scenes", nargs="+", default=SCENES)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
