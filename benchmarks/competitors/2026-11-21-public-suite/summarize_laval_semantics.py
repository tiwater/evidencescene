"""Aggregate complete named-target semantic replays, counting unknowns and misses."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(path, records):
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
    manifest = args.action / "sam-owner/results.json"
    report = summarize(args.receipt, json.loads(manifest.read_bytes())["records"])
    if report["action"] != args.action.name:
        parser.error("Action mismatch")
    print(json.dumps(report, indent=2, allow_nan=False))
