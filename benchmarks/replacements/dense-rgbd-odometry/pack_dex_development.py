"""Prepare replay-only inputs and separate scoring geometry for a registered DexYCB cohort."""

import argparse
import json
from pathlib import Path
import tarfile

import yaml

from cache_dex_development import SOURCES, COHORTS
from cache_dex_s0 import digest
from pack_dex_observations import pack
from score_dex_pair import MODELS


def prepare(data, original, cohort):
    plan = []
    for subject in SOURCES:
        folder = data / "data" / subject
        manifest = json.loads((folder / "manifest.json").read_text())
        if (manifest["subject"] != subject or manifest.get("cohort", "metric-prior") != cohort
                or tuple(manifest["cameras"]) != COHORTS[cohort][1] or len(manifest["actions"]) != 2):
            raise ValueError("subject archive differs from the registered cohort")
        for session, expected in sorted(manifest["actions"].items()):
            shard = folder / (session + ".tar")
            if digest(shard) != expected:
                raise ValueError(f"source shard digest mismatch for {session}")
            with tarfile.open(shard) as source:
                meta = yaml.safe_load(source.extractfile("meta.yml"))
            for camera in manifest["cameras"]:
                clip = pack(shard, original / "calibration.tar.gz", camera, data / "inputs")
                plan.append(dict(subject=subject, session=session, camera=camera, filename=clip.name,
                                 objects=meta["ycb_ids"], frames=meta["num_frames"]))

    wanted = {MODELS[target - 1] for clip in plan for target in clip["objects"]}
    with tarfile.open(original / "models-complete.tar.gz", "r|gz") as models:
        for item in models:
            path = Path(item.name)
            if item.isfile() and path.name == "points.xyz" and path.parent.name in wanted:
                dest = data / "models" / path.parent.name / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(models.extractfile(item).read())
                wanted.remove(path.parent.name)
                if not wanted:
                    break
    if wanted:
        raise ValueError(f"missing scoring geometry for {sorted(wanted)}")
    tmp = data / "plan.json.partial"
    tmp.write_text(json.dumps(plan, indent=2) + "\n")
    tmp.replace(data / "plan.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="cohort root with action shards under data/")
    parser.add_argument("original", type=Path, help="directory containing calibration and model archives")
    parser.add_argument("--cohort", required=True, choices=COHORTS)
    args = parser.parse_args()
    prepare(args.data, args.original, args.cohort)
