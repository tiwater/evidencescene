"""Fingerprint the offline reference assets and verify staged annotations against original archive bytes."""

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

from publication_pair import checksum


def check_moving_labels(archive_path, truth, frame_counts):
    expected = {
        (scene, f"{i:06d}.json")
        for scene, frames in frame_counts.items()
        for i in range(frames)
    }
    received = {scene: {} for scene in frame_counts}
    with tarfile.open(archive_path, "r|gz") as archive:
        for entry in archive:
            parts = Path(entry.name).parts
            if (
                len(parts) != 4
                or parts[2] != "trajectory"
                or (parts[1], parts[3]) not in expected
            ):
                continue
            scene, name = parts[1], parts[3]
            if not entry.isfile() or name in received[scene]:
                raise ValueError(f"ambiguous annotation member {entry.name}")
            value = hashlib.sha256(archive.extractfile(entry).read()).hexdigest()
            if checksum(truth / scene / name) != value:
                raise ValueError(
                    f"staged annotation differs from the original archive: {scene}/{name}"
                )
            received[scene][name] = value
    results = {}
    for scene, files in received.items():
        if len(files) != frame_counts[scene] or set(files) != {
            p.name for p in (truth / scene).glob("*.json")
        }:
            raise ValueError(f"incomplete or extra staged annotations in {scene}")
        manifest = "".join(f"{name} {files[name]}\n" for name in sorted(files))
        results[scene] = {
            "frames": len(files),
            "filename_and_sha256_digest": hashlib.sha256(manifest.encode()).hexdigest(),
        }
    return results


def reference_assets(clips, dex_shards, dex_original, ycb_work, ycb_original):
    recordings = {}
    moving = {}
    for clip in clips:
        if clip["dataset"] == "dex-s0":
            recordings.setdefault(clip["subject"], set()).add(clip["session"])
        elif clip["dataset"] == "ycb-m":
            moving[clip["session"]] = clip["frames"]
        else:
            raise ValueError(f"unknown collection {clip['dataset']}")
    manifests = {}
    for subject, sessions in sorted(recordings.items()):
        folder = dex_shards / subject
        path = folder / "manifest.json"
        meta = json.loads(path.read_bytes())
        if meta["source"]["subject"] != subject or set(meta["sessions"]) != sessions:
            raise ValueError(f"source recording roster differs for {subject}")
        for name, info in sorted(meta["sessions"].items()):
            if checksum(folder / (name + ".tar")) != info["shard_sha256"]:
                raise ValueError(f"DexYCB source shard differs: {subject}/{name}")
        manifests[subject] = {
            "manifest_sha256": checksum(path),
            "source_archive_sha256": meta["archive_sha256"],
            "source_drive_id": meta["source"]["drive_id"],
            "recordings": len(sessions),
        }
    return {
        "dex_original": {
            name: checksum(dex_original / name)
            for name in ("calibration.tar.gz", "models-complete.tar.gz")
        },
        "dex_subjects": manifests,
        "ycb_original": {
            name: checksum(ycb_original / name)
            for name in (
                "realsense_r200_annotations.tar.gz",
                "ycb_models_aligned_cm.tar.gz",
            )
        },
        "ycb_staged_truth": check_moving_labels(
            ycb_original / "realsense_r200_annotations.tar.gz",
            ycb_work / "truth",
            moving,
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "observation_roster",
        "dex_shards",
        "dex_original",
        "ycb_work",
        "ycb_original",
    ):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    clips = json.loads(gzip.decompress(args.observation_roster.read_bytes()))["clips"]
    print(
        json.dumps(
            reference_assets(
                clips,
                args.dex_shards,
                args.dex_original,
                args.ycb_work,
                args.ycb_original,
            ),
            indent=2,
            sort_keys=True,
        )
    )
