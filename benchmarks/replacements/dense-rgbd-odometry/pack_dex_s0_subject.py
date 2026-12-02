"""Stage a complete DexYCB s0 subject as observation-only clips for GPU workers."""

import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from cache_dex_s0 import CAMERAS, SUBJECTS, digest
from pack_dex_observations import pack


def stage(folder, calibration, dest):
    subject = folder.name
    source = json.loads((folder / "manifest.json").read_bytes())
    if (
        source["source"]["subject"] != subject
        or source["source"]["drive_id"] != SUBJECTS[subject]
        or tuple(source["cameras"]) != CAMERAS
        or len(source["sessions"]) != 20
    ):
        raise ValueError("unregistered s0 subject manifest")
    dest.mkdir(parents=True, exist_ok=True)
    clips = []
    for session, meta in sorted(source["sessions"].items()):
        shard = folder / (session + ".tar")
        if digest(shard) != meta["shard_sha256"]:
            raise ValueError(f"source shard checksum mismatch for {session}")
        for camera in CAMERAS:
            packet = pack(shard, calibration, camera, dest)
            with ZipFile(packet) as archive:
                info = json.loads(archive.read("camera.json"))
            if info["frames"] != meta["frames"] or not info["object_ids"]:
                raise ValueError(f"incomplete observation packet for {session}/{camera}")
            clips.append(dict(
                session=session, camera=camera, archive=packet.name,
                frames=info["frames"], targets=info["object_ids"],
            ))
    manifest = dict(subject=subject, calibration_sha256=digest(calibration), clips=clips)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        ready = Path(tmp) / "manifest.json"
        ready.write_text(json.dumps(manifest, indent=2) + "\n")
        ready.replace(dest / "manifest.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject_folder", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    report = stage(args.subject_folder, args.calibration, args.destination / args.subject_folder.name)
    print(report["subject"], len(report["clips"]), "observation packets", flush=True)
