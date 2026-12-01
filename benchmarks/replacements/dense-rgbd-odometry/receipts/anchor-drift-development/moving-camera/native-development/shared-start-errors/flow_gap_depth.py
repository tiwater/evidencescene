"""Compare measured and RGB-predicted range on identical dense foreground correspondences."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import gzip
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from evidencescene.tracking._context_rgbd_flow import WEIGHTS_SHA256, crop, load_model
from evidencescene.tracking._metric_bootstrap import MetricBootstrap
from evidencescene.tracking._reciprocal_foreground_pose import ForegroundCrop, ForegroundSource, matched_points
from calibrated_gap_depth import calibrated_depth
from shared_material_reach import consistent, fit_motion
import evaluate_descriptor_gaps as evaluation

ARMS = ("measured", "predicted")
ROOT = evaluation.PC / "flow-gap-depth"


def trace(packet, target, poses, model, prior):
    info = json.loads(packet.read("camera.json"))
    if target not in info["object_ids"] or info["frames"] != len(poses):
        raise ValueError("public enrollment differs")
    k = np.array(info["intrinsics"], float)

    @lru_cache(maxsize=5)
    def frame(i):
        return SimpleNamespace(color_rgb=cv2.cvtColor(evaluation.decode(packet, f"rgb/{i:06d}.jpg", 1), cv2.COLOR_BGR2RGB),
                               depth_mm=evaluation.decode(packet, f"depth/{i:06d}.png", -1),
                               mask=evaluation.decode(packet, f"seg/{i:06d}.png", -1) == target,
                               intrinsics=k, evidence_hash=None)

    @lru_cache(maxsize=5)
    def predicted(i):
        f = frame(i)
        return calibrated_depth(f.color_rgb, f.depth_mm, f.mask, prior)

    events = {arm: [] for arm in ARMS}
    last = None
    for i, pose in enumerate(poses):
        if pose is not None:
            last = i
            continue
        rows = {arm: dict(frame=i, result="no_supported_view", attempts=[]) for arm in ARMS}
        if last is not None:
            current = frame(i)
            region = crop(current)
            for j in dict.fromkeys((last, 0)):
                if poses[j] is None or region is None:
                    continue
                base = frame(j)
                source = ForegroundSource.observe(base, j, np.asarray(poses[j]))
                if source is None:
                    continue
                p, q, _, _ = matched_points(source, ForegroundCrop(*region), current, model)
                if len(p) < 16:
                    for row in rows.values():
                        if row["result"] != "supplement":
                            row["attempts"].append(dict(source=j, matches=len(p)))
                    continue
                for arm, row in rows.items():
                    if row["result"] == "supplement":
                        continue
                    sd, td = (base.depth_mm, current.depth_mm) if arm == "measured" else (predicted(j), predicted(i))
                    cv2.setRNGSeed(0)
                    relative, reasons = fit_motion(p, q, consistent(sd, base.mask, p), consistent(td, current.mask, q), k)
                    row["attempts"].append(dict(source=j, matches=len(p), reasons=reasons))
                    if relative is not None and reasons == ["supported", "supported"]:
                        row.update(result="supplement", source=j, pose=(relative @ poses[j]).tolist())
                if all(v["result"] == "supplement" for v in rows.values()):
                    break
        for arm, row in rows.items():
            events[arm].append(row)
    return events


def collect(cache, weights):
    model = load_model(weights)
    prior = MetricBootstrap()
    cv2.setNumThreads(1)
    sources = {p.name: evaluation.digest(p) for p in
               [Path(__file__), *(Path(inspect.getfile(f)) for f in
                 (calibrated_depth, MetricBootstrap, matched_points, load_model, fit_motion, evaluation.enrollment))]}
    for group in ("grasped", "remaining", "transfer"):
        records = {arm: [] for arm in ARMS}
        with ExitStack() as stack:
            for name, folder, filename, original, _, _, sha in evaluation.enrollment(cache, group, stack):
                packet = cache / folder / "inputs" / filename
                if evaluation.digest(packet) != original["archive_sha256"]:
                    raise ValueError("changed packet")
                target = int(name.split("/")[-1].split(".")[0])
                with ZipFile(packet) as z:
                    events = trace(z, target, original["poses"], model, prior)
                for arm in ARMS:
                    records[arm].append(dict(stream=name, baseline=sha, archive_sha256=original["archive_sha256"], events=events[arm]))
        for arm in ARMS:
            directory = ROOT / arm
            directory.mkdir(parents=True, exist_ok=True)
            data = dict(arm=arm, flow_weights=WEIGHTS_SHA256, metric_depth_weights=prior.artifact_sha256 if arm=="predicted" else None,
                        sources=sources, tracks=records[arm])
            (directory / f"{group}-decisions.json.gz").write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))
        print(group, len(records["predicted"]), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("cache", type=Path)
    parser.add_argument("flow_weights", type=Path)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.cache, args.flow_weights)
    else:
        for arm in ARMS:
            evaluation.OUT = ROOT / arm
            for group in ("grasped", "remaining", "transfer"):
                evaluation.score(args.cache, group)
