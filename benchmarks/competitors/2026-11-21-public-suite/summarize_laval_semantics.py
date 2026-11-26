"""Aggregate complete named-target semantic replays, counting unknowns and misses."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def check_boxes(row, owner_path):
    content = owner_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["mask_sha256"]:
        raise ValueError("Owner mask bytes differ from the inference receipt")
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        mask = archive["mask"].astype(bool)
    area = mask.sum()

    def iou(candidate):
        x, y, right, bottom = np.ceil(candidate["bbox_xyxy"]).astype(int)
        intersection = mask[y:bottom, x:right].sum()
        union = area + (right-x)*(bottom-y) - intersection
        return float(intersection / union) if union else 0.

    for policy in ("disabled", "passive", "conditional"):
        answer = row[policy]
        candidates = answer["candidates"]
        best = max(map(iou, candidates), default=0.)
        if best != answer["best_iou"] or answer["localized"] != (len(candidates) == 1 and best >= .5):
            raise ValueError(f"Localization mismatch in {policy}, frame {row['frame']}")
    inventory = row["inventory"]
    scores = list(map(iou, inventory))
    best = max(scores, default=0.)
    label = inventory[scores.index(best)]["label"] if best >= .5 and scores.count(best) == 1 else None
    if best != row["owner_label_iou"] or label != row["owner_label"]:
        raise ValueError(f"Inventory correspondence mismatch at frame {row['frame']}")


def summarize(path, action):
    records = json.loads((action / "sam-owner/results.json").read_bytes())["records"]
    content = path.read_bytes()
    run = json.loads(gzip.decompress(content) if path.suffix == ".gz" else content)
    rows = run["rows"]
    if len(rows) != len(records) or len(rows) != run["denominator"] or not rows:
        raise ValueError(f"Incomplete replay: {path}")
    labels = Counter()
    totals = {policy: Counter() for policy in ("disabled", "passive", "conditional")}
    for i, (row, record) in enumerate(zip(rows, records, strict=True)):
        if row["frame"] != i or record["index"] != i or row["mask_sha256"] != record["mask_sha256"]:
            raise ValueError(f"Frame or owner mismatch at {i}")
        rgb = (action / "sample" / f"{i}.png").read_bytes()
        if hashlib.sha256(rgb).hexdigest() != row["rgb_sha256"]:
            raise ValueError(f"RGB input mismatch at {i}")
        check_boxes(row, action / "sam-owner" / record["mask_artifact"])
        label = row["owner_label"]
        if label is None:
            labels["unknown"] += 1
        elif label.casefold() == run["query"].casefold():
            labels["correct"] += 1
        else:
            labels["other_label"] += 1
        for policy, counts in totals.items():
            answer = row[policy]
            n = len(answer["candidates"])
            if n != 1:
                counts["empty" if n == 0 else "multiple"] += 1
            elif answer["localized"]:
                counts["localized"] += 1
            else:
                counts["incorrect_single_box"] += 1
    if any(counts["localized"] != run["localized"][key] for key, counts in totals.items()):
        raise ValueError("Localization totals disagree")
    return {
        "action": run["action"], "query": run["query"], "frames": len(rows),
        "model": run["model"], "model_revision": run["model_revision"],
        "receipt_sha256": hashlib.sha256(content).hexdigest(),
        "full_image_owner_label": labels, "policy_answers": totals,
        "phrase_requests": sum(row["requested_phrase"] for row in rows),
        "first_queryable_s": run["first_queryable_s"], "load_s": run["load_s"],
        "peak_rss_kib": run["peak_rss_KiB_linux"],
        "update_ms": {str(q): float(np.percentile([row["update_ms"] for row in rows], q))
                      for q in (50, 95, 99)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    report = summarize(args.receipt, args.action)
    if report["action"] != args.action.name:
        parser.error("Action mismatch")
    print(json.dumps(report, indent=2, allow_nan=False))
