"""Diagnose first-view metric links using the four preregistered lags of every opened camera target."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from evidencescene.tracking._measured_gauge_link import FirstViewBearings

HERE = Path(__file__).resolve().parent
LAGS = (1, 4, 8, 16)


def load_frame(folder, index, target, k):
    stem = f"{index:06d}"
    images = []
    for suffix in (".jpg", ".depth.png", ".seg.png"):
        with Image.open(folder / (stem + suffix)) as img:
            images.append(np.array(img))
    rgb, z, seg = images
    depth = np.rint(z.astype(float) / 10).astype(np.uint16)
    mask = seg == target
    h = hashlib.sha256(k.tobytes())
    for a in (rgb, depth, mask):
        h.update(a)
    return SimpleNamespace(
        color_rgb=rgb,
        depth_mm=depth,
        mask=mask,
        intrinsics=k,
        evidence_hash=h.hexdigest(),
    )


def reference(folder, i, name):
    poses = json.loads((folder / f"{i:06d}.json").read_bytes())["objects"]
    obj = next((r for r in poses if r["class"] == name), None)
    if obj is None:
        return None
    t = np.asarray(obj["pose_transform_permuted"], dtype=float).T.copy()
    t[:3, :3] = Rotation.from_matrix(
        t[:3, :3] @ [[0, 0, 1], [1, 0, 0], [0, -1, 0]]
    ).as_matrix()
    t[:3, 3] /= 100
    return t


def movement_error(pose, src, dst):
    got = pose @ src
    return {
        "center_mm": float(1000 * np.linalg.norm(got[:3, 3] - dst[:3, 3])),
        "angle_deg": float(
            np.rad2deg(Rotation.from_matrix(got[:3, :3] @ dst[:3, :3].T).magnitude())
        ),
    }


def run(cache):
    cv2.setNumThreads(1)
    out = []
    registered = json.loads((HERE.parents[2] / "ycbm-scene-split.json").read_bytes())[
        "partitions"
    ]["development"]
    for dataset in (
        "rotation-transfer",
        "metric-transfer",
        "spatial-transfer",
        "link-transfer",
        "prior-transfer",
    ):
        data = cache / dataset / "data"
        for folder in sorted((data / "inputs").iterdir()):
            if folder.name not in registered:
                raise ValueError("only opened development scenes permitted")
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
            ids = {r["class"]: r["segmentation_class_id"] for r in objects}
            scores = (
                HERE.parent
                / "visible-surface-all-open"
                / folder.name
                / "paired-score.json"
            )
            rows = json.loads(scores.read_bytes())
            for r in rows:
                if r["first_visible"] is None:
                    continue
                idx = r["first_visible"]
                name = r["object"]
                first = load_frame(folder, idx, ids[name], k)
                tracker = FirstViewBearings(first, cuda=True)
                origin = reference(data / "truth" / folder.name, idx, name)
                intervals = []
                for lag in LAGS:
                    i = idx + lag
                    if i >= r["frames"]:
                        continue
                    f = load_frame(folder, i, ids[name], k)
                    cv2.setRNGSeed(0)
                    target = tracker.object_link(f)
                    cv2.setRNGSeed(0)
                    bg = tracker.scene_motion.estimate_background(f)
                    scene_pose = None if bg is None else np.linalg.inv(bg[0])
                    check = (
                        None if bg is None else tracker.scene_motion.link_target(f, bg)
                    )
                    truth = reference(data / "truth" / folder.name, i, name)
                    metrics = {}
                    if truth is not None and origin is not None:
                        for key, mat in (
                            ("target", None if target is None else target[0]),
                            ("background", scene_pose),
                            ("unmoved", np.eye(4)),
                        ):
                            if mat is not None:
                                metrics[key] = movement_error(mat, origin, truth)
                    intervals.append(
                        dict(
                            frame=i,
                            lag=lag,
                            observed_sha256=f.evidence_hash,
                            foreground_ranges=int(
                                np.count_nonzero(f.mask & (f.depth_mm > 0))
                            ),
                            background_pose=None if bg is None else scene_pose.tolist(),
                            target_pose=None if target is None else target[0].tolist(),
                            existing_verified=check is not None,
                            reference=metrics,
                        )
                    )
                out.append(
                    dict(
                        scene=folder.name,
                        target=name,
                        first=idx,
                        initial_sha256=first.evidence_hash,
                        baseline=r["candidate"],
                        frames=intervals,
                    )
                )
    if len(out) != 61 or len({r["scene"] for r in out}) != 10:
        raise ValueError("incomplete opened roster")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    print(
        json.dumps(run(**vars(p.parse_args())), allow_nan=False, separators=(",", ":"))
    )
