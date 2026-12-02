"""Replay surface alignment on every measured background link and independently score it."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from measure_links import HERE, load_frame, movement_error, reference
from surface_alignment import estimate


def observation_source(cache, scene, name):
    (root,) = [
        cache / d / "data"
        for d in (
            "rotation-transfer",
            "metric-transfer",
            "spatial-transfer",
            "link-transfer",
            "prior-transfer",
        )
        if (cache / d / "data/inputs" / scene).is_dir()
    ]
    folder = root / "inputs" / scene
    settings = json.loads((folder / "_camera_settings.json").read_bytes())[
        "camera_settings"
    ][0]["intrinsic_settings"]
    k = np.array(
        [
            [settings["fx"], settings.get("s", 0), settings["cx"]],
            [0, settings["fy"], settings["cy"]],
            [0, 0, 1.0],
        ],
        dtype=np.float32,
    )
    objects = json.loads((folder / "_object_settings.json").read_bytes())[
        "exported_objects"
    ]
    target = next(o["segmentation_class_id"] for o in objects if o["class"] == name)
    return root, folder, k, target


def run(cache, links):
    cv2.setNumThreads(1)
    source = json.loads(links.read_bytes())
    if len(source) != 61:
        raise ValueError("expected all opened visible tracks")
    result = []
    for row in source:
        scene, name, idx = (row[k] for k in ("scene", "target", "first"))
        root, folder, k, target = observation_source(cache, scene, name)
        first = load_frame(folder, idx, target, k)
        if first.evidence_hash != row["initial_sha256"]:
            raise ValueError("initial observation differs")
        results = []
        for v in row["frames"]:
            i = v["frame"]
            if v["background_pose"] is None:
                results.append(dict(frame=i, stage="no_scene_motion"))
                continue
            current = load_frame(folder, i, target, k)
            if current.evidence_hash != v["observed_sha256"]:
                raise ValueError("current observation differs")
            fit = estimate(first, current, np.array(v["background_pose"]))
            if fit.get("pose") is not None:
                ref = reference(root / "truth" / scene, i, name)
                origin = reference(root / "truth" / scene, idx, name)
                if ref is not None and origin is not None:
                    fit["error"] = movement_error(np.asarray(fit["pose"]), origin, ref)
            results.append(dict(frame=i, **fit))
        result.append(dict(scene=scene, target=name, frames=results))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("links", type=Path)
    print(
        json.dumps(run(**vars(p.parse_args())), allow_nan=False, separators=(",", ":"))
    )
