"""Evaluate depth priors only after inference against rendered target surfaces and real ranges."""

import argparse
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "depth-intervention"))
from check_alignment import observation_source
from measure_links import load_frame, reference
from prepare import check_render, render, sha, triangles


def summary(error):
    return dict(
        median_abs_mm=float(np.median(abs(error)) * 1000),
        median_signed_mm=float(np.median(error) * 1000),
        p90_abs_mm=float(np.quantile(abs(error), 0.9) * 1000),
    )


def run(cache, work, archives, include_map=False, calibrated=False):
    check_render()
    receipts = [
        json.loads((work / (name + ".json")).read_bytes())
        for name in ("depthanything", "depthpro")
    ]
    if include_map:
        report = json.loads((work / "map.json").read_bytes())
        for rgbd in (False, True):
            images = [r for r in report["results"] if r["provided_depth"] == rgbd]
            if (
                len(images) != 10
                or len({(r["scene"], r["frame"]) for r in images}) != 10
            ):
                raise ValueError("incomplete MapAnything image cohort")
            receipts.append(
                dict(
                    method="map_rgbd" if rgbd else "map_rgb",
                    model=report["weights"],
                    images=images,
                )
            )
    sources = [
        {(im["scene"], im["frame"]): im for im in rec["images"]} for rec in receipts
    ]
    tracks = json.loads(gzip.decompress((HERE.parent / "links.json.gz").read_bytes()))
    rows = []
    assets = {}
    meshes = work / "scoring-meshes"
    meshes.mkdir(exist_ok=True)
    with tarfile.open(archives / "ycb_models_aligned_cm.tar.gz") as t:
        for name in set(r["target"] for r in tracks):
            b = t.extractfile(
                f"ycb_models_aligned_cm/{name}/google_16k/textured.obj"
            ).read()
            f = meshes / (name + ".obj")
            f.write_bytes(b)
            points, faces = triangles(f)
            assets[name] = hashlib.sha256(b).hexdigest(), points * 0.01, faces
    for r in tracks:
        name, idx, scene = (r[k] for k in ("target", "first", "scene"))
        root, folder, k, target = observation_source(cache, scene, name)
        f = load_frame(folder, idx, target, k)
        if f.evidence_hash != r["initial_sha256"]:
            raise ValueError("different observation")
        image = folder / f"{idx:06d}.jpg"
        truth = reference(root / "truth" / scene, idx, name)
        digest, points, faces = assets[name]
        original = json.loads(
            (
                HERE.parents[2]
                / "moving-camera/visible-surface-all-open"
                / scene
                / "paired-score.json"
            ).read_bytes()
        )
        scored = next(row for row in original if row["object"] == name)
        if digest != scored["model_sha256"] or truth is None:
            raise ValueError("missing original scoring geometry")
        surface = render(
            points @ truth[:3, :3].T + truth[:3, 3], faces, k, *f.mask.shape
        )
        inner = cv2.erode(f.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        use = inner & np.isfinite(surface) & (surface > 0)
        if not use.any():
            raise ValueError("no comparable reference pixels")
        grids_by_method = {}
        reference_pixels = int(use.sum())
        for source, receipt in zip(sources, receipts, strict=True):
            record = source[scene, idx]
            packet = work / record["file"]
            if record["image_sha256"] != sha(image) or sha(packet) != record["sha256"]:
                raise ValueError("changed prediction")
            if "provided_depth" in record and (
                record["depth_sha256"] != sha(folder / f"{idx:06d}.depth.png")
                or record["calibration_sha256"] != sha(folder / "_camera_settings.json")
                or not np.array_equal(record["intrinsics"], k)
            ):
                raise ValueError("different MapAnything observation")
            with np.load(packet, allow_pickle=False) as grids:
                pair = tuple(
                    grids[key].astype(float) for key in ("direct", "reflected")
                )
            for grid in pair:
                if grid.shape != surface.shape:
                    raise ValueError("different image grid")
                use &= np.isfinite(grid) & (grid > 0)
            grids_by_method[receipt["method"]] = pair
        if not use.any() or (not include_map and int(use.sum()) != reference_pixels):
            raise ValueError("incomplete reference pixel coverage")
        if calibrated:
            from calibrated import surface_errors

            calibration = surface_errors(
                f, grids_by_method, receipts, use, surface, summary
            )
            rows.append(
                dict(
                    scene=scene,
                    target=name,
                    first=idx,
                    initial_sha256=f.evidence_hash,
                    scoring_mesh_sha256=digest,
                    reference_pixels=int(use.sum()),
                    initial_measured=int((f.mask & (f.depth_mm > 0)).sum()),
                    **calibration,
                )
            )
            continue
        predicted = []
        methods = {}
        for method, (direct, reflected) in grids_by_method.items():
            direct, reflected = direct[use], reflected[use]
            estimate = np.sqrt(direct * reflected)
            predicted.append(estimate)
            methods[method] = dict(
                **summary(estimate - surface[use]),
                flip_log_p90=float(np.quantile(abs(np.log(direct / reflected)), 0.9)),
            )
        measurement = use & (f.depth_mm > 0)
        agreement = np.abs(np.log(predicted[0] / predicted[1]))
        rows.append(
            dict(
                scene=scene,
                target=name,
                first=idx,
                initial_sha256=f.evidence_hash,
                scoring_mesh_sha256=digest,
                reference_pixels=int(use.sum()),
                **(
                    {"available_reference_pixels": reference_pixels}
                    if include_map
                    else {}
                ),
                mask_pixels=int(f.mask.sum()),
                initial_measured=int((f.mask & (f.depth_mm > 0)).sum()),
                reference_median_m=float(np.median(surface[use])),
                sensor=summary(f.depth_mm[measurement] * 0.001 - surface[measurement])
                if measurement.any()
                else None,
                methods=methods,
                between_model_log_p90=float(np.quantile(agreement, 0.9)),
                consensus=summary(np.sqrt(predicted[0] * predicted[1]) - surface[use]),
            )
        )
    return dict(model_weights={v["method"]: v["model"] for v in receipts}, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "work", "archives"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--calibrated",
        action="store_true",
        help="evaluate the SDK calibration on accepted filled pixels for each pretrained prior",
    )
    mode.add_argument(
        "--include-map",
        action="store_true",
        help="compare all four predictions on their common finite image pixels",
    )
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
