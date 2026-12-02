"""Independently reproduce the clean and dropout input identities from original sensor files."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from live_initialization import DEV_SOURCES, OUT, enrollment


def audit(cache, repo):
    cohort, _, plan = enrollment(repo)
    by_scene = defaultdict(list)
    for scene, obj in plan["original"]:
        by_scene[scene].append(obj)
    records = {}
    for scene, targets in by_scene.items():
        (folder,) = [
            cache / d / "data/inputs" / scene
            for d in DEV_SOURCES
            if (cache / d / "data/inputs" / scene).is_dir()
        ]
        camera = json.loads((folder / "_camera_settings.json").read_bytes())[
            "camera_settings"
        ][0]["intrinsic_settings"]
        k = np.array(
            [
                [camera["fx"], camera.get("s", 0), camera["cx"]],
                [0, camera["fy"], camera["cy"]],
                [0, 0, 1],
            ],
            np.float32,
        )
        objects = json.loads((folder / "_object_settings.json").read_bytes())[
            "exported_objects"
        ]
        ids = {r["class"]: r["segmentation_class_id"] for r in objects}
        hashes = {t: {c: hashlib.sha256(k.tobytes()) for c in plan} for t in targets}
        firsts = {}
        frames = len(list(folder.glob("*.seg.png")))
        for i in range(frames):
            with Image.open(folder / f"{i:06d}.jpg") as im:
                color = np.asarray(im.convert("RGB"))
            with Image.open(folder / f"{i:06d}.seg.png") as im:
                seg = np.asarray(im)
            with Image.open(folder / f"{i:06d}.depth.png") as im:
                depth = np.rint(np.asarray(im, dtype=float) / 10).astype(np.uint16)
            natural = hashlib.sha256(color)
            stripped = natural.copy()
            natural.update(depth)
            stripped.update(np.zeros_like(depth))
            for obj in targets:
                mask = seg == ids[obj]
                if obj not in firsts:
                    if not mask.any():
                        continue
                    firsts[obj] = dict(
                        first=i,
                        measured_scene=int(np.count_nonzero(depth)),
                        measured_foreground=int(np.count_nonzero(depth[mask])),
                        foreground_pixels=int(mask.sum()),
                    )
                for condition, h in hashes[obj].items():
                    prefix = (
                        stripped
                        if condition == "drop-first" and i == firsts[obj]["first"]
                        else natural
                    )
                    packet = prefix.copy()
                    packet.update(mask)
                    h.update(i.to_bytes(8, "big"))
                    h.update(packet.digest())
        for obj in targets:
            key = f"{scene}/{obj}"
            if firsts[obj]["first"] != cohort[scene, obj]["first_visible"]:
                raise ValueError("incorrect first public mask")
            records[key] = dict(
                **firsts[obj], hashes={c: h.hexdigest() for c, h in hashes[obj].items()}
            )
    OUT.mkdir(exist_ok=True)
    (OUT / "input-audit.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


if __name__ == "__main__":
    entries = audit(*map(Path, sys.argv[1:3]))
    print(f"Rehashed both input conditions for {len(entries)} streams")
