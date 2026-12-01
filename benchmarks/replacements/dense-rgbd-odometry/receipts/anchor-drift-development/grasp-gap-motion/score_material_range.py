"""Score sparse range predictions on the annotated mesh at their exact returned pixels."""

import argparse
import json
import io
import tarfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from material_audit import (
    COHORTS,
    HERE,
    MODELS,
    decode_grid,
    render,
    sample,
    sha,
    stats,
    triangles,
)


def score(cache, models, forecasts):
    predictions = json.loads(forecasts.read_bytes())
    oracle = {
        (r["subject"], r["recording"], r["camera"], r["target"]): r
        for r in json.loads(
            (cache / "material-motion-audit/surfaces.json").read_bytes()
        )
    }
    paired = []
    totals = Counter()
    absolute = {"sensor": [], "forecast": []}
    for r in predictions:
        sub, rec, cam, obj = key = tuple(
            r[k] for k in ("subject", "recording", "camera", "target")
        )
        meta = oracle.pop(key)
        path = next(
            cache / f
            for f in COHORTS.values()
            if (cache / f / "inputs" / f"{rec}-{cam}-{r['source_sha256']}.zip").exists()
        )
        source = path / "inputs" / f"{rec}-{cam}-{r['source_sha256']}.zip"
        model = models / MODELS[obj - 1] / "textured_simple.obj"
        shard = path / "data" / sub / (rec + ".tar")
        if (
            sha(source) != r["source_sha256"]
            or sha(model) != meta["model_sha256"]
            or sha(shard) != meta["reference_sha256"]
        ):
            raise ValueError("range audit source differs")
        xyz, faces = triangles(model)
        errors = {v["frame"]: v["interval_add_mm"] for v in meta["frames"]}
        rows = []
        with ZipFile(source) as z, tarfile.open(shard) as tf:
            info = json.loads(z.read("camera.json"))
            k = np.array(info["intrinsics"])
            slot = yaml.safe_load(tf.extractfile("meta.yml"))["ycb_ids"].index(obj)
            if len(r["frames"]) != info["frames"]:
                raise ValueError("missing forecast frames")
            for i, f in enumerate(r["frames"]):
                totals["frames"] += 1
                if f is None:
                    continue
                totals["forecast_frames"] += 1
                with np.load(
                    io.BytesIO(tf.extractfile(f"{cam}/labels_{i:06d}.npz").read())
                ) as archive:
                    pose = archive["pose_y"][slot]
                if not pose.any():
                    continue
                pred = np.asarray(f["xyz_pixels_m"])
                d = decode_grid(z, "depth", f"{i:06d}")
                mask = decode_grid(z, "seg", f"{i:06d}") == obj
                truth = render(xyz @ pose[:, :3].T + pose[:, 3], faces, k, *d.shape)
                zr = sample(truth, pred[:, :2]) * 1000.0
                sensor = sample(d, pred[:, :2])
                valid = np.isfinite(zr) & sample(mask, pred[:, :2])
                same = valid & (sensor > 0)
                former = abs(sensor[same] - zr[same])
                now = abs(1000 * pred[same, 2] - zr[same])
                # Thresholds distinguish agreement from large range deviations on this diagnostic only.
                totals["common_pixels"] += len(now)
                totals["sensor_over50_pixels"] += int((former > 50).sum())
                totals["over50_brought_within20"] += int(
                    ((former > 50) & (now <= 20)).sum()
                )
                totals["within20_moved_over50"] += int(
                    ((former <= 20) & (now > 50)).sum()
                )
                totals["sensor_within20_pixels"] += int((former <= 20).sum())
                absolute["sensor"].extend(former)
                absolute["forecast"].extend(now)
                rows.append(
                    dict(
                        frame=i,
                        lags=f["lags"],
                        valid_forecast=stats(abs(1000 * pred[valid, 2] - zr[valid])),
                        sensor=stats(former),
                        forecast_on_measured=stats(now),
                        interval_add_mm=errors.get(i),
                    )
                )
        paired.append(
            dict(subject=sub, recording=rec, camera=cam, target=obj, rows=rows)
        )
    if oracle or len(predictions) != 48:
        raise ValueError("expected entire development roster")
    return dict(
        totals=totals,
        matched_pixel_errors_mm={k: stats(v) for k, v in absolute.items()},
        streams=paired,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "models", "forecasts"):
        p.add_argument(k, type=Path)
    print(
        json.dumps(
            score(**vars(p.parse_args())), allow_nan=False, separators=(",", ":")
        )
    )
