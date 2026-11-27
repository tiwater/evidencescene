"""Replay the frozen default on an archived single-object DexYCB grasp and score its trajectory."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

from qualify import score
from suite_common import polar_so3
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive.resolve()))
    from input_source import DATA, load_frames, sha

    frames, receipt = load_frames()
    native = args.archive / "runs/bundletrack"
    if json.loads((native / "input-receipt.json").read_text()) != receipt:
        raise ValueError("native replay source mismatch")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    backend = MultiviewRgbdBackend(device=args.device)
    poses = []
    try:
        for i, rgb, depth, _, k, raw in frames:
            ts = 1_000_000_000 + i * 33_333_333
            frame = RegisteredBundleTrackInput(
                (
                    "dexycb",
                    0,
                    receipt["camera"],
                    receipt["session"],
                    "color",
                    "rgbd",
                    receipt["object_class"],
                ),
                ts,
                ts,
                rgb,
                depth,
                raw,
                k,
                receipt["frames"][i]["label_sha256"],
            )
            poses.append(backend.track_registered(frame)["camera_from_object"])
    finally:
        backend.close()
    object_class = receipt["object_class"]
    digests = {
        "025_mug": "5ed579ff021939935bfc200aa1652ff1e1ff6a85f791aa30cd5ab96c3604e858",
        "024_bowl": "987a06197558c309c928633ad993c9ad506df33a77588d0e8ed2829a09572f43",
    }
    model = DATA.parent / ("models-" + object_class.replace("_", "-")) / "textured_simple.obj"
    if sha(model) != digests[object_class]:
        raise ValueError("grasp object model checksum mismatch")
    vertices = trimesh.load(model, process=False, maintain_order=True).vertices
    labels = json.loads((DATA / "receipt.json").read_text())
    idx = labels["grasp_index"]
    rows = json.loads((native / "results.json").read_text())["records"]
    if [r["index"] for r in rows] != list(range(len(poses))):
        raise ValueError("native frame identity mismatch")
    truth, current, baseline = [], [], []
    for i, row in enumerate(rows):
        with np.load(DATA / f"labels_{i:06d}.npz", allow_pickle=False) as data:
            ref = data["pose_y"][idx]
        if not ref.any():
            if i == 0:
                raise ValueError("missing initialization reference")
            continue
        truth.append(np.vstack([ref, [0, 0, 0, 1]]))
        current.append(np.asarray(poses[i]) if poses[i] is not None else None)
        baseline.append(
            polar_so3(row["camera_from_object"])
            if row["status"] == "candidate" and row["native_entry_calls"] == 1
            else None
        )
    result = dict(
        device=args.device,
        object_class=object_class,
        session=receipt["session"],
        camera=receipt["camera"],
        candidate=score(current, truth, vertices),
        bundletrack=score(baseline, truth, vertices),
        missing_reference=len(rows) - len(truth),
        model_sha256=sha(model),
        baseline_sha256=sha(native / "results.json"),
        source_sha256=receipt["original_receipt_sha256"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output / "poses.json.gz", "wt") as f:
        json.dump(poses, f)
    (args.output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
