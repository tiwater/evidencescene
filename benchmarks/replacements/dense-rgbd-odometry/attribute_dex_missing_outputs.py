"""Locate missing publications within opened DexYCB trajectories for both GPU trackers."""

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from cache_dex_s0 import digest
from compare_dex_development_accuracy import track
from replay_dex_observations import decode


def publication_states(poses):
    """Describe an outage retrospectively. A missing initial pose prevents gauge alignment."""
    if poses[0] is None:
        return ["missing_initial_gauge"] * len(poses)
    last = max(i for i, pose in enumerate(poses) if pose is not None)
    states = ["published" if pose is not None else "interior_gap" for pose in poses[:last + 1]]
    return states + ["terminal_gap"] * (len(poses) - len(states))


def analyze(data, sdk, native):
    def key(row):
        return tuple(row[k] for k in ("subject", "session", "camera", "target"))

    sdk_rows = {key(row): row for row in json.loads((sdk / "summary.json").read_text())["rows"]}
    native_rows = {key(row): row for row in json.loads((native / "rows.json").read_text())}
    if sdk_rows.keys() != native_rows.keys():
        raise ValueError("unmatched stream roster")

    totals = defaultdict(Counter)
    rows = []
    shards = {}
    with tarfile.open(sdk / "candidate-tracks.tar.gz") as local, tarfile.open(native / "paired-tracks.tar.gz") as remote:
        for clip in json.loads((data / "plan.json").read_text()):
            subject, session, camera = (clip[k] for k in ("subject", "session", "camera"))
            shard = data / "data" / subject / (session + ".tar")
            if shard not in shards:
                shards[shard] = digest(shard)
            packet = data / "inputs" / clip["filename"]
            packet_hash = digest(packet)
            with ZipFile(packet) as inputs:
                initial_mask = decode(inputs, "seg/000000.png", cv2.IMREAD_UNCHANGED)
                initial_depth = decode(inputs, "depth/000000.png", cv2.IMREAD_UNCHANGED)
            with tarfile.open(shard) as archive:
                meta = yaml.safe_load(archive.extractfile("meta.yml"))
                valid = []
                for i in range(clip["frames"]):
                    member = archive.extractfile(f"{camera}/labels_{i:06d}.npz")
                    with np.load(io.BytesIO(member.read()), allow_pickle=False) as labels:
                        valid.append(labels["pose_y"].any(axis=(1, 2)))
            for slot, obj in enumerate(clip["objects"]):
                identifier = (subject, session, camera, obj)
                s, n = sdk_rows.pop(identifier), native_rows.pop(identifier)
                if meta["ycb_ids"][slot] != obj or shards[shard] != n["action_sha256"]:
                    raise ValueError(f"unexpected reference at {identifier}")
                if n["status"] != "scored":
                    if s["candidate"]["denominator"]:
                        raise ValueError("inconsistent exclusions")
                    continue
                a = track(local, f"{subject}/{session}/{camera}/{obj}.json.gz", s["candidate"]["trajectory_sha256"])
                b = track(remote, f"results/control/{subject}--{session}--{camera}/{obj}.json.gz", n["trajectory_sha256"]["bundletrack"])
                if packet_hash != a["archive_sha256"] or packet_hash != b["archive_sha256"]:
                    raise ValueError(f"unexpected observation packet at {identifier}")
                if a["decoded_inputs_sha256"] != b["decoded_inputs_sha256"] or not valid[0][slot]:
                    raise ValueError(f"input mismatch at {identifier}")
                pairs = Counter()
                for i, (x, y, labeled) in enumerate(zip(publication_states(a["poses"]), publication_states(b["poses"]), valid, strict=True)):
                    if i and labeled[slot]:
                        pairs[(x, y)] += 1
                for side, scores in enumerate((s["candidate"], n["bundletrack"])):
                    published = sum(count for states, count in pairs.items() if states[side] == "published")
                    if published != scores["published"] or sum(pairs.values()) != scores["denominator"]:
                        raise ValueError(f"cannot reproduce publication counts for {identifier}")
                counts = {f"{x}/{y}": count for (x, y), count in sorted(pairs.items())}
                subset = "grasped" if slot == meta["ycb_grasp_ind"] else "other"
                totals[subset].update(counts)
                totals["all"].update(counts)
                mask = initial_mask == obj
                rows.append(dict(subject=subject, session=session, camera=camera, target=obj, subset=subset,
                                 initial_mask_pixels=int(mask.sum()), initial_positive_depth_pixels=int((mask & (initial_depth > 0)).sum()),
                                 counts=counts))
    if sdk_rows or native_rows:
        raise ValueError("benchmark plan omitted registered streams")
    return dict(sdk=sdk.name, native=native.name, counts=totals, scored_tracks=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "sdk", "native", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.data, args.sdk, args.native), indent=2) + "\n")
