"""Compute first-view depth errors, including recording-level paired calibration differences."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(raw, calibrated):
    rows = raw["rows"]
    paired = calibrated["rows"]
    keys = ("scene", "target", "initial_sha256", "scoring_mesh_sha256", "reference_pixels")
    if len(rows) != 61 or any(any(a[k] != b[k] for k in keys) for a, b in zip(rows, paired, strict=True)):
        raise ValueError("different first views, scoring inputs or evaluation pixels")
    result = dict(common_pixels=sum(x["reference_pixels"] for x in rows),
                  rendered_pixels=sum(x["available_reference_pixels"] for x in rows), models={})
    for name in raw["model_weights"]:
        values = [x["methods"][name]["median_abs_mm"] for x in rows]
        sparse = [v for v, x in zip(values, rows) if x["initial_measured"] <= 10]
        full = [x["calibration_methods"][name] for x in paired]
        comparable = [x["paired_surface_error"]["median_abs_mm"] for x in full if x["paired_surface_error"]]
        result["models"][name] = dict(raw_median_mm=float(np.median(values)),
                                     raw_above_100mm=sum(v > 100 for v in values),
                                     sparse_targets=len(sparse), sparse_raw_median_mm=float(np.median(sparse)),
                                     comparable_filled_targets=len(comparable),
                                     comparable_calibrated_median_mm=float(np.median(comparable)))
    scene_differences = {}
    for row in paired:
        a, b = [row["calibration_methods"][n]["paired_surface_error"] for n in ("map_rgb", "depthpro")]
        if a and b:
            scene_differences.setdefault(row["scene"], []).append(a["median_abs_mm"]-b["median_abs_mm"])
    means = np.array([np.mean(v) for _, v in sorted(scene_differences.items())])
    samples = np.random.default_rng(20261201).choice(means, (20000, len(means))).mean(axis=1)
    result["map_rgb_minus_depthpro_mm"] = dict(
        per_scene_mean={s:float(np.mean(v)) for s,v in sorted(scene_differences.items())},
        scene_balanced_mean=float(means.mean()), paired_scene_bootstrap95=np.quantile(samples, [.025, .975]).tolist(),
        seed=20261201, replicates=len(samples))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("calibrated", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(json.loads(a.scores.read_text()), json.loads(a.calibrated.read_text())), indent=2))
