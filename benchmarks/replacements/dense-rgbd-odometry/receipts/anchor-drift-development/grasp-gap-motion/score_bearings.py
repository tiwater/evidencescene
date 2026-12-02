"""Independently score causal gap proposals against original development annotations."""

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "depth-intervention"))
from assess import full_score, sha
from diagnose_dex_native_only import measure
from publication_comparison import publication_comparison
from qualify import polar_so3
from score_dex_pair import MODELS
from transfer_reentry import COHORTS


def evaluate(cache, proposals):
    raw_rows = json.loads(proposals.read_bytes())
    predicted = {r["name"]: r for r in raw_rows}
    if len(raw_rows) != 202 or len(predicted) != len(raw_rows):
        raise ValueError("incomplete or duplicated SDK development roster")
    totals = Counter()
    rows = []
    for suffix, folder in COHORTS.items():
        receipts = (
            HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        )
        original = (
            receipts.parent
            / json.loads((receipts / "archived-native-accuracy.json").read_bytes())[
                "native_receipt"
            ]
        )
        refs = {
            (r["subject"], r["session"], r["camera"], r["target"]): r
            for r in json.loads((original / "rows.json").read_bytes())
        }
        with tarfile.open(receipts / "candidate-tracks.tar.gz") as tf:
            for row in json.loads((receipts / "summary.json").read_bytes())["rows"]:
                sub, rec, cam, obj = (
                    row[k] for k in ("subject", "session", "camera", "target")
                )
                native = refs[sub, rec, cam, obj]
                key = f"{sub}/{rec}/{cam}/{obj}.json.gz"
                proposal = predicted.pop(key)
                data = tf.extractfile(key).read()
                if (
                    hashlib.sha256(data).hexdigest() != proposal["raw_sha256"]
                    or proposal["raw_sha256"] != row["candidate"]["trajectory_sha256"]
                ):
                    raise ValueError("original SDK trajectory differs")
                raw = json.loads(gzip.decompress(data))
                if (
                    raw["archive_sha256"] != proposal["input_sha256"]
                    or raw["decoded_inputs_sha256"] != native["observation_sha256"]
                ):
                    raise ValueError("original observation differs")
                old = raw["poses"]
                gaps = proposal["gaps"]
                if set(map(int, gaps)) != {i for i, p in enumerate(old) if p is None}:
                    raise ValueError("unexpected proposal roster")
                totals.update(g["stage"] for g in gaps.values())
                scores = {
                    k: row["candidate"][k]
                    for k in ("auc", "denominator", "published", "over90")
                }
                updated = scores.copy()
                added = []
                news = {
                    int(k): g["pose"]
                    for k, g in gaps.items()
                    if g["stage"] == "accepted"
                }
                if news:
                    shard = cache / folder / "data" / sub / (rec + ".tar")
                    model = cache / folder / "models" / MODELS[obj - 1] / "points.xyz"
                    if (
                        sha(shard) != native["action_sha256"]
                        or sha(model) != native["model_sha256"]
                    ):
                        raise ValueError("changed scoring evidence")
                    truth = []
                    with tarfile.open(shard) as arc:
                        idx = yaml.safe_load(arc.extractfile("meta.yml"))[
                            "ycb_ids"
                        ].index(obj)
                        for i in range(len(old)):
                            with np.load(
                                io.BytesIO(
                                    arc.extractfile(f"{cam}/labels_{i:06d}.npz").read()
                                )
                            ) as lab:
                                ref = lab["pose_y"][idx]
                            truth.append(
                                np.vstack([ref, [0, 0, 0, 1]]) if ref.any() else None
                            )
                    points = np.loadtxt(model)
                    original_score = full_score(old, truth, points)
                    if any(
                        abs(original_score[k] - v) > 1e-10 for k, v in scores.items()
                    ):
                        raise ValueError("different original score")
                    poses = [news.get(i, v) for i, v in enumerate(old)]
                    assessed = full_score(poses, truth, points)
                    updated = {k: assessed[k] for k in scores}
                    if poses[0] is not None:
                        adjust = np.linalg.solve(polar_so3(poses[0]), truth[0])
                        center = np.r_[points.mean(axis=0), 1.0]
                        axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
                        for i, p in news.items():
                            if i and truth[i] is not None:
                                added.append(
                                    {
                                        "frame": i,
                                        **measure(
                                            polar_so3(p) @ adjust,
                                            polar_so3(truth[i]),
                                            points,
                                            center,
                                            axis,
                                        ),
                                    }
                                )
                rows.append(
                    {
                        "name": key,
                        "subject": sub,
                        "recording": rec,
                        "grasped": row["grasped"],
                        "additions": added,
                        "sdk": scores,
                        "native": native["bundletrack"],
                        "candidate": updated,
                    }
                )
    reports = {}
    for label, group in (("all", rows), ("grasped", [r for r in rows if r["grasped"]])):
        reports[label] = {
            arm: publication_comparison(
                ((r["subject"], r["recording"], r[arm], r["candidate"]) for r in group),
                {(r["subject"], r["recording"]) for r in group},
            )
            for arm in ("sdk", "native")
        }
    return {"stages": dict(totals), "rows": rows, "results": reports}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "proposals"):
        p.add_argument(key, type=Path)
    print(json.dumps(evaluate(**vars(p.parse_args())), indent=2, allow_nan=False))
