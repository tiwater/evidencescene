"""Replay three archived moving-camera object tracks using identical frame-one starts."""

import argparse
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

from qualify import score, polar_so3
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replay(archive, suffix, output, device):
    from input_source import DATA, load_frames, select_start, _members

    native = archive / "runs" / ("bundletrack-" + suffix)
    source_bytes = (native / "input-receipt.json").read_bytes()
    source = json.loads(source_bytes)
    model = source["object_class"]
    scene = source["trajectory"].split("/")[1]
    frames, receipt = load_frames(model, scene)
    frames, receipt = select_start(frames, receipt, source["original_start_index"])
    if receipt != source:
        raise ValueError("native and current inputs differ")
    records_bytes = (native / "results.json").read_bytes()
    records = json.loads(records_bytes)["records"]
    if [r["index"] for r in records] != list(range(len(frames))):
        raise ValueError("native frame order differs")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    backend = MultiviewRgbdBackend(device=device)
    poses = []
    try:
        for i, rgb, depth, _, k, mask in frames:
            ts = records[i]["synthetic_timestamp_ns"]
            frame = RegisteredBundleTrackInput(
                ("ycbm", 0, "r200", scene, "color", "rgbd", model),
                int(ts),
                int(ts),
                rgb,
                depth,
                mask,
                k,
                receipt["frames"][i]["raw_mask_u8_sha256"],
            )
            poses.append(backend.track_registered(frame)["camera_from_object"])
    finally:
        backend.close()
    del frames
    old_score = json.loads((archive / f"model-score-{suffix}.json").read_text())
    with tarfile.open(DATA / "ycb_models_aligned_cm.tar.gz") as tar:
        obj = tar.extractfile(
            f"ycb_models_aligned_cm/{model}/google_16k/textured.obj"
        ).read()
    if digest(obj) != old_score["model_sha256"]:
        raise ValueError("model checksum mismatch")
    vertices = (
        np.array(
            [line.split()[1:4] for line in obj.splitlines() if line.startswith(b"v ")],
            dtype=float,
        )
        / 100
    )
    annotations = _members(
        DATA / "realsense_r200_annotations.tar.gz", (".json",), source["trajectory"]
    )
    refs, candidate, native_poses = [], [], []
    for row, measured, baseline in zip(receipt["frames"], poses, records, strict=True):
        raw = annotations[f"{row['original_index']:06d}.json"]
        if digest(raw) != row["annotation_sha256"]:
            raise ValueError("annotation checksum mismatch")
        objects = [x for x in json.loads(raw)["objects"] if x["class"] == model]
        if not objects:
            if row["index"] == 0:
                raise ValueError("missing initial reference")
            continue
        transform = np.array(
            objects[0]["pose_transform_permuted"], dtype=float
        ).T.copy()
        transform[:3, :3] = transform[:3, :3] @ [[0, 0, 1], [1, 0, 0], [0, -1, 0]]
        transform[:3, 3] /= 100
        refs.append(polar_so3(transform))
        candidate.append(np.array(measured) if measured is not None else None)
        native_poses.append(
            polar_so3(baseline["camera_from_object"])
            if baseline["native_entry_calls"] == 1 and baseline["status"] == "candidate"
            else None
        )
    baseline_score = score(native_poses, refs, vertices)
    archived = old_score["bundletrack"]
    expected = (
        sum(
            max(0, 1 - row["add_mm"] / 100)
            for row in archived["rows"]
            if row["add_mm"] is not None
        )
        / archived["denominator"]
    )
    if (
        baseline_score["denominator"] != archived["denominator"]
        or abs(baseline_score["auc"] - expected) > 1e-5
    ):
        raise ValueError(f"archive rescore differs: {baseline_score} vs {expected}")
    # A tracker unable to initialize has no frame-zero gauge. All frames are failures.
    if candidate[0] is None:
        candidate_score = dict(
            auc=0.0, published=0, denominator=len(refs) - 1, over90=0
        )
    else:
        candidate_score = score(candidate, refs, vertices)
    out = output / model
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "poses.json.gz", "wt") as f:
        json.dump(poses, f)
    result = dict(
        scene=scene,
        object_class=model,
        device=device,
        original_start_index=source["original_start_index"],
        frames=len(poses),
        missing_reference=len(poses) - len(refs),
        model_sha256=digest(obj),
        input_receipt_sha256=digest(source_bytes),
        baseline_sha256=digest(records_bytes),
        candidate=candidate_score,
        bundletrack=baseline_score,
    )
    (out / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(model, candidate_score, baseline_score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive.resolve()))
    for suffix in ("start1", "wood-start1", "scene2-cracker"):
        replay(args.archive, suffix, args.output, args.device)
