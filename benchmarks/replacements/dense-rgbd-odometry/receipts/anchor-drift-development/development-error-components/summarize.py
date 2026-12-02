"""Describe model-center, angular and frame-to-frame error on jointly published poses."""

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def summarize(data):
    table = {}
    fields = (
        "center_mm",
        "lateral_center_mm",
        "absolute_depth_center_mm",
        "signed_depth_center_mm",
        "angle_deg",
        "rotation_displacement_mm",
        "center_error_step_mm",
        "rotation_error_step_deg",
    )
    for condition, record in data.items():
        left, right = [record[arm] for arm in ("candidate", "bundletrack")]
        if [r["frame"] for r in left] != [r["frame"] for r in right]:
            raise ValueError("different reference frames")
        valid = np.array(
            ["add_mm" in a and "add_mm" in b for a, b in zip(left, right, strict=True)]
        )
        report = dict(labeled=len(left), jointly_published=int(valid.sum()))
        for arm, stream in (("candidate", left), ("bundletrack", right)):
            paired = [r for r, keep in zip(stream, valid, strict=True) if keep]
            result = dict(
                auc=np.mean([r["credit"] for r in stream]),
                quarter_auc=[
                    np.mean([stream[i]["credit"] for i in indices])
                    for indices in np.array_split(np.arange(len(stream)), 4)
                ],
            )
            for field in fields:
                rows = [
                    row[field]
                    for row, a, b in zip(stream, left, right, strict=True)
                    if a.get(field) is not None and b.get(field) is not None
                ]
                result[field] = np.percentile(rows, [50, 95]).tolist() if rows else None
            result["jointly_published_mean_add_mm"] = (
                np.mean([r["add_mm"] for r in paired]) if paired else None
            )
            report[arm] = result
        table[condition] = report
    return table


if __name__ == "__main__":
    frames = json.loads(gzip.decompress((HERE / "frames.json.gz").read_bytes()))
    print(json.dumps(summarize(frames), indent=2, allow_nan=False))
