"""Measure the accuracy available from a second causal tracker only at primary abstentions."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import yaml

from assess import HERE, full_score, sha
from publication_comparison import publication_comparison
from score_dex_pair import MODELS
from transfer_reentry import COHORTS


def identity(row):
    return tuple(row[v] for v in ("subject", "recording", "camera", "target"))


def evaluate(cache):
    primary = HERE.parent / "grasp-gap-motion"
    alternate = HERE / "full-range-transfer"
    scores = [json.loads(path.read_bytes()) for path in (
        primary / "full-sdk-scores.json", alternate / "registration-range-d5bfc50-scores.json"
    )]
    by_key = [{identity(r): r for r in score["rows"]} for score in scores]
    if set(by_key[0]) != set(by_key[1]) or len(by_key[0]) != 202:
        raise ValueError("development roster differs")
    datasets = {}
    for suffix, name in COHORTS.items():
        root = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        native = json.loads((root / "archived-native-accuracy.json").read_bytes())["native_receipt"]
        for row in json.loads((root.parent / native / "rows.json").read_bytes()):
            key = tuple(row[v] for v in ("subject", "session", "camera", "target"))
            datasets[key] = cache / name, row
    rows, additions = [], []
    with tarfile.open(primary / "full-sdk-trajectories.tar.gz") as a, tarfile.open(
        alternate / "registration-range-d5bfc50-trajectories.tar.gz"
    ) as b:
        for key in sorted(by_key[0]):
            sub, rec, cam, target = key
            name = f"{sub}/{rec}/{cam}/{target}.json.gz"
            trajectories = []
            for arc, expected in zip((a,b), by_key, strict=True):
                blob = arc.extractfile(name).read()
                if hashlib.sha256(blob).hexdigest() != expected[key]["sha256"]:
                    raise ValueError("trajectory digest differs")
                trajectories.append(json.loads(gzip.decompress(blob)))
            old, new = trajectories
            for k in ("decoded_inputs_sha256","archive_sha256","target","host_boot_sha256","gpu"):
                if old[k] != new[k]:
                    raise ValueError(f"unpaired {k}")
            poses = list(old["poses"])
            indices = []
            if old["poses"][0] is not None and old["poses"][0] == new["poses"][0]:
                for i,(p,q) in enumerate(zip(old["poses"],new["poses"],strict=True)):
                    if p is None and q is not None:
                        indices.append(i)
                        poses[i] = q
            base_score = by_key[0][key]["candidate"]
            actual = base_score
            if indices:
                dataset, origin = datasets[key]
                shard = dataset / "data" / sub / (rec+".tar")
                mesh = dataset / "models" / MODELS[target-1] / "points.xyz"
                if sha(shard) != origin["action_sha256"] or sha(mesh) != origin["model_sha256"]:
                    raise ValueError("source reference differs")
                points = np.loadtxt(mesh)
                truth = []
                with tarfile.open(shard) as t:
                    slot = yaml.safe_load(t.extractfile("meta.yml"))["ycb_ids"].index(target)
                    for i in range(len(poses)):
                        with np.load(io.BytesIO(t.extractfile(f"{cam}/labels_{i:06d}.npz").read())) as labels:
                            value = labels["pose_y"][slot]
                        truth.append(np.vstack((value,[0,0,0,1])) if value.any() else None)
                if full_score(old["poses"], truth, points) != base_score:
                    raise ValueError("source score differs")
                actual = full_score(poses, truth, points)
                additions.append(dict(stream=name,frames=indices,primary=base_score,combined=actual))
            rows.append((sub,rec,base_score,actual))
    return dict(
        primary=scores[0]["candidate"], alternate=scores[1]["candidate"], additions=additions,
        comparison=publication_comparison(rows, {(r[0],r[1]) for r in rows}),
    )


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    print(json.dumps(evaluate(p.parse_args().cache), indent=2, allow_nan=False))
