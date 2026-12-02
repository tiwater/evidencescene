"""Independently check archived DexYCB native inputs and paired CUDA scores."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from qualify import polar_so3

RECEIPTS = Path(__file__).parent / "receipts"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(folder, source, native, model, target):
    card = json.loads((folder / "score.json").read_bytes())
    for path, field in (
        (source / "receipt.json", "source_sha256"),
        (native / "results.json", "baseline_sha256"),
        (model, "model_sha256"),
    ):
        if sha(path.read_bytes()) != card[field]:
            raise ValueError(f"Digest mismatch for {path}")
    manifest = json.loads((source / "receipt.json").read_bytes())
    slot = manifest["ycb_ids"].index(target)
    sdk = json.loads(gzip.decompress((folder / "poses.json.gz").read_bytes()))
    rows = json.loads((native / "results.json").read_bytes())["records"]
    calls = json.loads((native / "tracker-boundary.json").read_bytes())
    if len(rows) != manifest["frames"] or any(
        r["native_entry_calls"] not in (0, 1) for r in rows
    ):
        raise ValueError("Unexpected native frame or invocation count")
    expected = [i for i, r in enumerate(rows) if r["native_entry_calls"] == 1]
    if [r["index"] for r in calls] != expected:
        raise ValueError(
            "Native invocation indices differ from the archived trajectory"
        )
    by_index = {r["index"]: r for r in calls}
    vertices = (
        np.loadtxt(model)
        if model.suffix == ".xyz"
        else np.asarray(
            trimesh.load(model, process=False, maintain_order=True).vertices
        )
    )
    poses = {
        "candidate": sdk,
        "bundletrack": [
            polar_so3(r["camera_from_object"])
            if r["status"] == "candidate" and i in by_index
            else None
            for i, r in enumerate(rows)
        ],
    }
    gauge = {}
    scores = {arm: dict(auc=0.0, published=0, over90=0, denominator=0) for arm in poses}
    missing = 0
    for i, (entry, row, _) in enumerate(
        zip(manifest["records"], rows, sdk, strict=True)
    ):
        if entry["index"] != i or row["index"] != i:
            raise ValueError("Unexpected frame order")
        paths = {
            "rgb": source / f"color_{i:06d}.jpg",
            "depth": source / f"aligned_depth_to_color_{i:06d}.png",
            "label": source / f"labels_{i:06d}.npz",
        }
        for key, path in paths.items():
            if sha(path.read_bytes()) != entry[key + "_sha256"]:
                raise ValueError(f"Changed input {path}")
        with np.load(paths["label"], allow_pickle=False) as label:
            raw_mask = np.uint8(label["seg"] == target)
            ref = label["pose_y"][slot]
        if i in by_index:
            rgb = cv2.cvtColor(cv2.imread(str(paths["rgb"])), cv2.COLOR_BGR2RGB)
            depth = cv2.imread(str(paths["depth"]), -1).astype(np.float32) / 1000
            mask = cv2.erode(raw_mask, np.ones((3, 3), np.uint8))
            actual = dict(
                index=i,
                rgb_sha256=sha(rgb),
                depth_m_sha256=sha(depth),
                mask_sha256=sha(mask),
                intrinsics=manifest["intrinsics"],
            )
            if actual != by_index[i]:
                raise ValueError(f"Decoded native input mismatch at {native}/{i}")
        if not ref.any():
            if i == 0:
                raise ValueError("Missing reference at initialization")
            missing += 1
            continue
        truth = np.vstack((ref, [0, 0, 0, 1]))
        for arm, chain in poses.items():
            if i == 0:
                gauge[arm] = (
                    np.linalg.solve(chain[0], truth) if chain[0] is not None else None
                )
                continue
            stats = scores[arm]
            stats["denominator"] += 1
            if chain[i] is None or gauge[arm] is None:
                continue
            estimate = chain[i] @ gauge[arm]
            delta = (vertices @ estimate[:3, :3].T + estimate[:3, 3]) - (
                vertices @ ref[:, :3].T + ref[:, 3]
            )
            stats["auc"] += max(0.0, 1 - 10 * np.linalg.norm(delta, axis=1).mean())
            stats["published"] += 1
            stats["over90"] += int(np.trace(estimate[:3, :3].T @ ref[:, :3]) < 1)
    for arm, stats in scores.items():
        stats["auc"] /= stats["denominator"]
        for key, value in stats.items():
            if not np.isclose(value, card[arm][key], atol=1e-10, rtol=0):
                raise ValueError(f"{folder}/{arm}/{key} differs from stored score")
    if missing != card["missing_reference"]:
        raise ValueError("Reference coverage changed")
    return dict(
        native_calls=len(calls),
        annotated_after_init=scores["candidate"]["denominator"],
        scores=scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticos_root", type=Path)
    parser.add_argument("point_models", type=Path)
    args = parser.parse_args()
    data = args.ticos_root / "artifacts/public-benchmark-dexycb-20261029"
    papers = args.ticos_root / "docs/papers"
    results = {}
    for target, name in (
        (1, "002_master_chef_can"),
        (13, "024_bowl"),
        (15, "035_power_drill"),
    ):
        native = (
            papers
            / f"dexycb-multiobject-development-20261029/runs/bundletrack-{target}"
        )
        results[name] = audit(
            RECEIPTS / "sdk-cuda-edges/dex" / name,
            data / "second-camera",
            native,
            args.point_models / name / "points.xyz",
            target,
        )
    for experiment, camera, target, name, path in (
        ("public", "first-camera", 13, "024-bowl", "dex-camera-pair/cuda/public"),
        (
            "second-camera",
            "second-camera",
            13,
            "024-bowl",
            "dex-camera-pair/cuda/second-camera",
        ),
        (
            "subject02",
            "subject02-first-camera",
            14,
            "025-mug",
            "sdk-cuda-subject02-mug",
        ),
    ):
        native = papers / f"dexycb-{experiment}-development-20261029/runs/bundletrack"
        results[experiment] = audit(
            RECEIPTS / path,
            data / camera,
            native,
            data / ("models-" + name) / "textured_simple.obj",
            target,
        )
    print(json.dumps(results, indent=2, allow_nan=False))
