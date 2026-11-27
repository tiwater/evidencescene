"""Aggregate the frozen candidates with equal sequence weights and clustered YCB intervals."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from qualify import YCB_SPEC_BY_ID


def object_cluster_summary(differences):
    if set(differences) != set(YCB_SPEC_BY_ID):
        raise ValueError("the object-cluster interval requires all registered recordings")
    objects = {}
    for name, delta in sorted(differences.items()):
        objects.setdefault(YCB_SPEC_BY_ID[name].ycb_object, []).append(delta)
    # Enumerate every resampling of five object clusters, preserving their sequences.
    boot = [
        np.mean(list(itertools.chain.from_iterable(objects[k] for k in sample)))
        for sample in itertools.product(objects, repeat=len(objects))
    ]
    return dict(
        paired_delta_object_bootstrap_percentile_95=np.percentile(boot, [2.5, 97.5]).tolist(),
        object_mean_deltas={k: np.mean(v) for k, v in objects.items()},
    )


def aggregate(root, arm, dataset):
    scores = [
        json.loads(p.read_text())
        for p in sorted((root / arm / dataset).glob("*/score.json"))
    ]
    expected = 9 if dataset in ("reference", "generated") else 3
    if len(scores) != expected:
        raise ValueError(f"incomplete {arm}/{dataset}, found {len(scores)}")
    out = {}
    for name in ("candidate", "bundletrack"):
        rows = [s[name] for s in scores]
        out[name] = dict(
            mean_auc=np.mean([r["auc"] for r in rows]),
            published=sum(r["published"] for r in rows),
            denominator=sum(r["denominator"] for r in rows),
            over90=sum(r["over90"] for r in rows),
        )
        if all("update_p50_ms" in r for r in rows):
            for k in ("update_p50_ms", "update_p95_ms"):
                out[name]["median_sequence_" + k] = np.median([r[k] for r in rows])
    out["sequence_wins"] = sum(
        s["candidate"]["auc"] > s["bundletrack"]["auc"] for s in scores
    )
    out["sequences"] = len(scores)
    if dataset in ("reference", "generated"):
        differences = {
            s["sequence"]: s["candidate"]["auc"] - s["bundletrack"]["auc"] for s in scores
        }
        out.update(object_cluster_summary(differences))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = {
        arm: {
            dataset: aggregate(args.receipts, arm, dataset)
            for dataset in ("reference", "generated", "laval", "dex")
        }
        for arm in ("patches", "edges")
    }
    args.output.write_text(json.dumps(out, indent=2) + "\n")
