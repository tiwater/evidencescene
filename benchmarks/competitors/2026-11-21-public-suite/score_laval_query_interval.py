"""Replay periodic named queries and score the last observed image box on each current frame."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def score(action, receipts):
    path = receipts / f"{action.name}.json.gz"
    content = path.read_bytes()
    run = json.loads(gzip.decompress(content))
    digest = hashlib.sha256(content).hexdigest()
    checked = json.loads((receipts / f"{action.name}-summary.json").read_bytes())
    records = json.loads((action / "sam-owner/results.json").read_bytes())["records"]
    if checked["receipt_sha256"] != digest or run["action"] != action.name or len(records) != run["denominator"]:
        raise ValueError("Action, receipt hash or denominator mismatch")
    results = {k: dict(queries=0, localized=0, lost_vs_fresh=0, gained_vs_fresh=0,
                       summed_recorded_query_ms=0.) for k in (1, 2, 4, 8)}
    for i, (row, record) in enumerate(zip(run["rows"], records, strict=True)):
        mask_bytes = (action / "sam-owner" / record["mask_artifact"]).read_bytes()
        if (i != row["frame"] or i != record["index"] or row["mask_sha256"] != record["mask_sha256"]
                or hashlib.sha256(mask_bytes).hexdigest() != row["mask_sha256"]):
            raise ValueError(f"Reference mismatch at frame {i}")
        with np.load(io.BytesIO(mask_bytes), allow_pickle=False) as data:
            mask = data["mask"].astype(bool)
        area = int(mask.sum())
        fresh = row["conditional"]["localized"]
        for interval, total in results.items():
            source_index = i - i % interval
            source = run["rows"][source_index]
            if source_index == i:
                total["queries"] += 1
                total["summed_recorded_query_ms"] += source["update_ms"]
            boxes = source["conditional"]["candidates"]
            overlap = 0.
            if len(boxes) == 1:
                left, top, right, bottom = np.ceil(boxes[0]["bbox_xyxy"]).astype(int)
                intersection = int(mask[top:bottom, left:right].sum())
                union = area + (bottom-top)*(right-left) - intersection
                overlap = intersection/union if union else 0.
            localized = overlap >= .5
            if source_index == i and (localized != fresh or (len(boxes)==1 and overlap != row["conditional"]["best_iou"])):
                raise ValueError(f"Fresh score mismatch at frame {i}")
            total["localized"] += int(localized)
            total["lost_vs_fresh"] += int(fresh and not localized)
            total["gained_vs_fresh"] += int(localized and not fresh)
    return dict(frames=len(records), receipt_sha256=digest, intervals=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("laval_root", "receipts", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = {name: score(args.laval_root / name, args.receipts)
              for name in ("clock-hard", "clock-full", "cookiejar")}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
