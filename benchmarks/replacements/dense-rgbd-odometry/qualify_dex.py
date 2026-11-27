"""Evaluate the frozen candidate against the paired, checksum-bound DexYCB archive."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from qualify import score
from suite_common import polar_so3
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive.resolve()))
    from input_source import load, IDS

    frames, receipt = load()
    cv2.setNumThreads(1)
    for slot, (obj, model) in enumerate(
        zip(IDS, ("002_master_chef_can", "024_bowl", "035_power_drill"), strict=True)
    ):
        cv2.setRNGSeed(0)
        backend = MultiviewRgbdBackend(edge_refinement=args.edges, device=args.device)
        baseline = args.archive / f"runs/bundletrack-{obj}"
        assert json.loads((baseline / "input-receipt.json").read_text()) == receipt
        path = baseline / "results.json"
        records = json.loads(path.read_text())["records"]
        assert [r["index"] for r in records] == list(range(len(frames)))
        pred, bt, truth = [], [], []
        for i, rgb, depth, _, k, raw, labels in frames:
            ts = 1_000_000_000 + i * 33_333_333
            frame = RegisteredBundleTrackInput(
                (
                    "dexycb",
                    0,
                    receipt["camera"],
                    receipt["session"],
                    "color",
                    "rgbd",
                    obj,
                ),
                ts,
                ts,
                rgb,
                depth,
                raw[slot],
                k,
                receipt["frames"][i]["label_sha256"],
            )
            result = backend.track_registered(frame)
            current = result["camera_from_object"]
            pred.append(np.asarray(current) if current is not None else None)
            row = records[i]
            bt.append(
                polar_so3(row["camera_from_object"])
                if row["status"] == "candidate" and row["native_entry_calls"] == 1
                else None
            )
            truth.append(
                np.vstack((labels[slot], [0, 0, 0, 1])) if labels[slot].any() else None
            )
        backend.close()
        keep = [i for i, pose in enumerate(truth) if pose is not None]
        assert keep[0] == 0
        model_path = args.models / model / "points.xyz"
        vertices = np.loadtxt(model_path)
        ref = [truth[i] for i in keep]
        dest = args.output / model
        dest.mkdir(exist_ok=True, parents=True)
        with gzip.open(dest / "poses.json.gz", "wt") as f:
            json.dump([p.tolist() if p is not None else None for p in pred], f)
        out = dict(
            sequence=model,
            candidate=score([pred[i] for i in keep], ref, vertices),
            bundletrack=score([bt[i] for i in keep], ref, vertices),
            source_sha256=receipt["source_receipt_sha256"],
            baseline_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
            missing_reference=len(frames) - len(keep),
        )
        (dest / "score.json").write_text(json.dumps(out, indent=2) + "\n")
        print(model, out["candidate"], out["bundletrack"], flush=True)


if __name__ == "__main__":
    main()
