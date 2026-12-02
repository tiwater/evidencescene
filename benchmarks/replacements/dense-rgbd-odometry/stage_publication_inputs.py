"""Verify the complete observation-only release roster and pack reserved YCB-M groups for transfer."""

import argparse
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from cache_dex_s0 import CAMERAS, SUBJECTS, digest
from PIL import Image


def unique_members(actual, expected, path):
    names = list(actual)
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError(f"missing, extra or duplicate observation files in {path}")


def dex_roster(source, freeze):
    clips = []
    for subject in freeze["subjects"]:
        folder = source / subject["subject"]
        manifest = folder / "manifest.json"
        if digest(manifest) != subject["manifest_sha256"]:
            raise ValueError(f"input manifest changed: {manifest}")
        metas = json.loads(manifest.read_bytes())
        seen = set()
        for item in metas["clips"]:
            session, camera = item["session"], item["camera"]
            key = (session, camera)
            if key in seen or camera not in CAMERAS:
                raise ValueError(f"invalid camera roster in {manifest}")
            seen.add(key)
            packet = folder / item["archive"]
            sha = digest(packet)
            if packet.name != f"{session}-{camera}-{sha}.zip":
                raise ValueError(f"packet checksum differs: {packet}")
            frames = item["frames"]
            targets = item["targets"]
            names = {"camera.json"}
            for i in range(frames):
                names.update(
                    (f"rgb/{i:06d}.jpg", f"depth/{i:06d}.png", f"seg/{i:06d}.png")
                )
            with ZipFile(packet) as z:
                unique_members(z.namelist(), names, packet)
                camera_info = json.loads(z.read("camera.json"))
            if (
                set(camera_info) != {"frames", "object_ids", "intrinsics"}
                or camera_info["frames"] != frames
                or camera_info["object_ids"] != targets
                or len(set(targets)) != len(targets)
                or not all(type(k) is int and 1 <= k <= 21 for k in targets)
            ):
                raise ValueError(f"invalid public camera metadata: {packet}")
            matrix = np.asarray(camera_info["intrinsics"])
            if (
                matrix.shape != (3, 3)
                or matrix.dtype.kind not in "fiu"
                or not np.isfinite(matrix).all()
            ):
                raise ValueError(f"invalid intrinsics in {packet}")
            clips.append(
                {
                    "dataset": "dex-s0",
                    "subject": folder.name,
                    "session": session,
                    "camera": camera,
                    "sha256": sha,
                    "frames": frames,
                    "targets": targets,
                    "file": str(packet.relative_to(source)),
                    "bytes": packet.stat().st_size,
                }
            )
        if (
            len(seen) != subject["clips"]
            or len({s for s, _ in seen}) != 20
            or sum(row["frames"] for row in metas["clips"]) != subject["frames"]
            or sum(len(row["targets"]) for row in metas["clips"]) != subject["targets"]
        ):
            raise ValueError(f"incorrect official subject roster at {manifest}")
    if len(clips) != 1280 or {c["subject"] for c in clips} != set(SUBJECTS):
        raise ValueError("expected all 1,280 official camera clips")
    return clips


def ycb_roster(source, split, dest):
    clips = []
    for scene in split["partitions"]["reserved_test"]:
        folder = source / scene
        frames = split["frame_counts"][scene]
        names = {"_camera_settings.json", "_object_settings.json"}
        for i in range(frames):
            names.update((f"{i:06d}.jpg", f"{i:06d}.depth.png", f"{i:06d}.seg.png"))
        unique_members((f.name for f in folder.iterdir()), names, folder)
        camera = json.loads((folder / "_camera_settings.json").read_bytes())
        settings = json.loads((folder / "_object_settings.json").read_bytes())
        if (
            set(camera) != {"camera_settings"}
            or len(camera["camera_settings"]) != 1
            or set(camera["camera_settings"][0]) != {"intrinsic_settings"}
            or set(settings) != {"exported_objects"}
        ):
            raise ValueError(f"unexpected camera or object metadata in {scene}")
        intr = camera["camera_settings"][0]["intrinsic_settings"]
        if set(intr) != {"fx", "fy", "cx", "cy", "s"} or not all(
            type(v) in (int, float) and np.isfinite(v) for v in intr.values()
        ):
            raise ValueError(f"invalid public intrinsics in {scene}")
        objects = settings["exported_objects"]
        if len(objects) != 21 or any(
            set(o) != {"class", "segmentation_class_id"} for o in objects
        ):
            raise ValueError(f"unexpected object settings in {scene}")
        targets = [o["class"] for o in objects]
        if (
            len(set(targets)) != 21
            or len({o["segmentation_class_id"] for o in objects}) != 21
        ):
            raise ValueError("duplicate registered object")
        first_visible = {name: None for name in targets}
        classes = {o["segmentation_class_id"]: o["class"] for o in objects}
        for i in range(frames):
            with Image.open(folder / f"{i:06d}.seg.png") as image:
                observed = np.unique(np.asarray(image))
            for class_id in observed:
                obj = classes.get(int(class_id))
                if obj is not None and first_visible[obj] is None:
                    first_visible[obj] = i
        with TemporaryDirectory(dir=dest) as temp:
            tmp = Path(temp) / "inputs.tar"
            with tarfile.open(tmp, "w") as packet:
                for name in sorted(names):
                    f = folder / name
                    member = tarfile.TarInfo(f"{scene}/{name}")
                    member.size = f.stat().st_size
                    with f.open("rb") as raw:
                        packet.addfile(member, raw)
            sha = digest(tmp)
            path = dest / f"{scene}-{sha}.tar"
            if path.exists():
                if digest(path) != sha:
                    raise ValueError(f"corrupt cache: {path}")
            else:
                tmp.replace(path)
        clips.append(
            {
                "dataset": "ycb-m",
                "session": scene,
                "sha256": sha,
                "frames": frames,
                "targets": targets,
                "file": path.name,
                "first_visible": first_visible,
                "bytes": path.stat().st_size,
            }
        )
    return clips


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dex_observations", "ycb_inputs", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    receipts = Path(__file__).parent / "receipts"
    dex = receipts / "dex-s0-inputs.json"
    split = receipts / "ycbm-scene-split.json"
    clips = dex_roster(a.dex_observations, json.loads(dex.read_bytes()))
    clips += ycb_roster(a.ycb_inputs, json.loads(split.read_bytes()), a.output)
    plan = {
        "dex_freeze_sha256": digest(dex),
        "ycb_split_sha256": digest(split),
        "clips": clips,
    }
    with TemporaryDirectory(dir=a.output) as temp:
        staged = Path(temp) / "plan.json"
        staged.write_text(
            json.dumps(plan, sort_keys=True, separators=(",", ":")) + "\n"
        )
        staged.replace(a.output / "plan.json")
    print(
        digest(a.output / "plan.json"),
        len(clips),
        sum(len(r["targets"]) for r in clips),
    )
