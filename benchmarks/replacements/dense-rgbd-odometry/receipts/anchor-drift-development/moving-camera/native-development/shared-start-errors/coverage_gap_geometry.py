"""Offline geometry diagnostic on every native-only observation in both opened panels."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.tracking._metric_bootstrap import MetricBootstrap

from cache_dex_s0 import digest
from changed_dex_errors import scoring_data
from matched_coverage import PC, original_panel, transfer_panel
from prepare import render, triangles
from replay_dex_observations import decode
from score_dex_pair import MODELS
from shared_material_reach import accuracy, apply, consistent, correspond, fit_motion


def evaluate(cache, panel, coverage, *, require_color, rendered, prior=None):
    scores = json.loads(gzip.decompress(coverage.read_bytes()))["tracks"]
    details = []
    mesh_cache = {}
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        for name, cohort, reference, sources, _, decoded in panel(cache, stack):
            requested = {row["frame"]: row["native"] for row in scores[name] if row["group"] == "native_only"}
            if not requested:
                continue
            run = sources["pure"]
            subject, session, camera, filename = name.split("/")
            target = int(filename.split(".")[0])
            truth, mesh = scoring_data(cache, cohort, subject, session, camera, target, run["frames"], reference, mesh_cache)
            packet, = (cache / cohort / "inputs").glob("*" + run["archive_sha256"] + ".zip")
            if digest(packet) != run["archive_sha256"] or run["decoded_inputs_sha256"] != decoded:
                raise ValueError(f"incorrect public packet at {name}")
            shape = cache / "material-motion-audit/models" / MODELS[target - 1] / "textured_simple.obj"
            vertices, faces = triangles(shape)
            gauge = np.linalg.solve(run["poses"][0], truth[0]) if run["poses"][0] is not None else None
            with ZipFile(packet) as z:
                k = np.array(json.loads(z.read("camera.json"))["intrinsics"])

                @lru_cache(maxsize=8)
                def view(i):
                    depth = decode(z, f"depth/{i:06d}.png", -1)
                    mask = decode(z, f"seg/{i:06d}.png", -1) == target
                    rgb = decode(z, f"rgb/{i:06d}.jpg", 1)
                    if prior is not None:
                        from calibrated_gap_depth import calibrated_depth
                        depth = calibrated_depth(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth, mask, prior)
                    surface = render(apply(truth[i], vertices), faces, k, *depth.shape)
                    return rgb, mask, depth, surface

                @lru_cache(maxsize=16)
                def edge(j, i):
                    if truth[j] is None or truth[i] is None:
                        return None
                    a, b = view(j), view(i)
                    p, q, _, _, sd, td, _ = correspond(a, b, k, truth[i] @ np.linalg.inv(truth[j]), require_color=require_color)
                    if rendered:
                        sd, td = sd * .001, td * .001
                    else:
                        sd, td = consistent(a[2], a[1], p), consistent(b[2], b[1], q)
                    cv2.setRNGSeed(0)
                    transform, _ = fit_motion(p.astype(float), q.astype(float),
                                              sd, td, k)
                    return transform

                last, chain = None, None
                for i in range(max(requested) + 1):
                    if run["poses"][i] is not None and gauge is not None:
                        last, chain = i, np.eye(4)
                        continue
                    if last is not None and chain is not None:
                        motion = edge(i - 1, i)
                        chain = motion @ chain if motion is not None else None
                    if i not in requested:
                        continue
                    row = dict(stream=name, frame=i, last_issued=last, native=requested[i], paths={})
                    details.append(row)
                    if last is None or truth[last] is None:
                        continue
                    issued = np.asarray(run["poses"][last]) @ gauge
                    row["source_error"] = accuracy(issued, truth[last], mesh)
                    for method, motion in (("adjacent", chain), ("direct", edge(last, i))):
                        if motion is not None:
                            row["paths"][method] = dict(issued=accuracy(motion @ issued, truth[i], mesh),
                                                        true_source=accuracy(motion @ truth[last], truth[i], mesh))
    if len(details) != sum(r["group"] == "native_only" for track in scores.values() for r in track):
        raise ValueError("not every native-only observation was audited")
    summary = {}
    for method in ("direct", "adjacent"):
        valid = [r for r in details if method in r["paths"]]
        summary[method] = dict(total=len(details), fitted=len(valid), issued_positive_credit=sum(
            r["paths"][method]["issued"]["add_mm"] < 100 for r in valid), issued_lower_add_than_native=sum(
            r["paths"][method]["issued"]["add_mm"] < r["native"]["add_mm"] for r in valid),
            true_source_under_15deg=sum(r["paths"][method]["true_source"]["angle_deg"] < 15 for r in valid),
            issued_under_15deg=sum(r["paths"][method]["issued"]["angle_deg"] < 15 for r in valid))
    return dict(frame_scores_sha256=digest(coverage), summary=summary, frames=details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--learned-depth", action="store_true")
    args = p.parse_args()
    root = PC / "transfer-three-trackers"
    result = {}
    prior = None
    modes = (("color_and_sensor", True, False), ("visibility_and_sensor", False, False), ("visibility_and_rendered", False, True))
    if args.learned_depth:
        from calibrated_gap_depth import calibrated_depth
        import inspect
        if digest(Path(inspect.getfile(MetricBootstrap))) != "86e6aa1a6485227ae6ef33edc0681f9f5120762fd29a4c82f5e826746fe0bcf0":
            raise ValueError("changed metric prior")
        prior = MetricBootstrap()
        modes = (("visibility_and_predicted", False, False),)
    for mode, require_color, rendered in modes:
        result[mode] = {label: evaluate(args.cache, panel, root / file, require_color=require_color, rendered=rendered, prior=prior)
                        for label, panel, file in (("additional", transfer_panel, "coverage.json.gz"),
                                                   ("original", original_panel, "coverage-original.json.gz"))}
    print({m: {k: v["summary"] for k, v in panels.items()} for m, panels in result.items()})
    if prior is not None:
        result["depth_model"] = dict(checkpoint=prior.artifact_sha256,
                                     implementation=digest(Path(inspect.getfile(MetricBootstrap))),
                                     calibration=digest(Path(inspect.getfile(calibrated_depth))))
    args.out.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
