"""Causally compare two frozen pose streams using the same raw RGB-D observations."""

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from qualify import default_paths, score, YCB_SPEC_BY_ID
from suite_common import (
    open_laval_observations,
    load_laval_reference,
    sample_mesh_surface_points,
    load_ycb_sequence_stems,
    load_ycb_gt_poses,
    load_obj_vertices,
    ycb_mask_folder,
    read_ycb_mask,
)
from evidencescene.tracking._multiview_registration import (
    calibrated_crop,
    transform,
    lift,
)


def exposure(rgb, mm, mask, k):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    support = np.ascontiguousarray((mask > 0) & (mm > 0), np.uint8)
    if cv2.countNonZero(support) < 30:
        return None
    image, mask, depth, k = calibrated_crop(gray, support, mm * 0.001, k)
    image = cv2.GaussianBlur(image, (5, 5), 1.2)
    y, x = np.nonzero(cv2.erode(mask, np.ones((3, 3), np.uint8))[::4, ::4])
    y, x = 4 * y, 4 * x
    return (
        image,
        mask,
        depth,
        k,
        lift(np.column_stack((x, y)), depth[y, x], k),
        image[y, x].astype(float),
        (y // 16) * 12 + x // 16,
    )


def predict(src, dst, relative):
    image, mask, depth, k = dst[:4]
    points = transform(src[4], relative)
    pixels = (
        points[:, :2] / np.maximum(0.01, points[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
    )
    u, v = np.rint(pixels).astype(int).T
    h, w = mask.shape
    support = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (points[:, 2] > 0.01)
    u, v = u.clip(0, w - 1), v.clip(0, h - 1)
    dz = points[:, 2] - depth[v, u]
    support &= (mask[v, u] > 0) & (np.abs(dz) < 0.018)
    intensity = cv2.remap(
        image, pixels[:, 0].astype("f"), pixels[:, 1].astype("f"), cv2.INTER_LINEAR
    ).ravel()
    cost = np.log1p(((src[5] - intensity) / 12) ** 2) + np.log1p((dz / 0.004) ** 2)
    return support, cost


def compare(src, dst, motions):
    if min(len(src[4]), len(dst[4])) < 24:
        return None
    (a, ea), (b, eb) = [predict(src, dst, m) for m in motions]
    keep = a & b
    if keep.sum() < 24:
        return None
    cells = src[6][keep]
    counts = np.bincount(cells)
    good = counts >= 2
    if good.sum() < 6:
        return None
    diffs = np.bincount(cells, weights=(ea - eb)[keep].clip(-3, 3))[good] / counts[good]
    return np.clip(diffs.mean() / (0.10 + diffs.std() / np.sqrt(len(diffs))), -3, 3)


def blend(a, b, pivot, weight):
    if a is None or b is None:
        return a if b is None else b
    # Interpolate translation at the observed object, in the shared initial gauge.
    axis = cv2.Rodrigues(b[:3, :3] @ a[:3, :3].T)[0]
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(axis * weight)[0] @ a[:3, :3]
    result[:3, 3] = (
        (1 - weight) * (a[:3, :3] @ pivot + a[:3, 3])
        + weight * (b[:3, :3] @ pivot + b[:3, 3])
        - result[:3, :3] @ pivot
    )
    return result


def replay(frames, arms, k):
    memory = {}
    initialized = False
    log_odds = 0.0
    pivot = None
    paths = {"equal": [], "measured": []}
    weights = []
    for i, (rgb, mm, mask) in enumerate(frames):
        poses = [stream[i] for stream in arms]
        if not initialized:
            available = [pose is not None for pose in poses]
            if any(available) and not all(available):
                raise ValueError("incompatible first-observation gauges")
            initialized = all(available)
        current = exposure(rgb, mm, mask, k)
        if current is not None and all(p is not None for p in poses):
            if pivot is None and len(current[4]):
                pivot = transform(
                    np.median(current[4], axis=0)[None], np.linalg.inv(poses[0])
                )[0]
            selected = {min(memory)} if memory else set()
            for age in (1, 8, 32, 128):
                if memory:
                    selected.add(min(memory, key=lambda j: abs(i - j - age)))
            evidence = []
            for j in sorted(selected):
                older, prev = memory[j]
                moves = [now @ np.linalg.inv(past) for now, past in zip(poses, prev)]
                votes = [
                    compare(older, current, moves),
                    compare(current, older, [np.linalg.inv(m) for m in moves]),
                ]
                if all(v is not None for v in votes):
                    evidence.append(np.mean(votes))
            if evidence:
                log_odds = 0.85 * log_odds + 0.15 * np.mean(evidence)
            memory[i] = current, poses
            memory = {
                j: v
                for j, v in memory.items()
                if j == min(memory) or j == i or (j % 8 == 0 and i - j <= 144)
            }
        weight = 1 / (1 + np.exp(-2 * log_odds))
        weights.append(float(weight))
        for name, w in [("equal", 0.5), ("measured", weight)]:
            estimate = blend(*poses, np.zeros(3) if pivot is None else pivot, w)
            paths[name].append(estimate)
    return paths, weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("laval", "ycb"))
    p.add_argument("sequence")
    p.add_argument("mask", choices=("generated", "reference"))
    p.add_argument("arms", nargs=2, type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    paths = default_paths()
    if a.dataset == "laval":
        seq = paths["laval_root"] / a.sequence
        raw, k = open_laval_observations(seq)
        frames = ((f["rgb"], f["depth_mm"], f["mask"]) for f in raw)
        size = len(raw)
    else:
        seq = paths["ycb_root"] / a.sequence
        stems = load_ycb_sequence_stems(seq)
        k = np.loadtxt(seq / "cam_K.txt")
        md = ycb_mask_folder(paths, a.sequence, a.mask)

        def observations():
            for i, stem in enumerate(stems):
                rgb = cv2.cvtColor(
                    cv2.imread(str(seq / "rgb" / f"{stem}.png")), cv2.COLOR_BGR2RGB
                )
                depth = cv2.imread(str(seq / "depth" / f"{stem}.png"), -1)
                yield rgb, depth, read_ycb_mask(md, a.mask, i, stem, depth.shape)

        frames = observations()
        size = len(stems)
    arms = []
    for directory in a.arms:
        with gzip.open(directory / "poses.json.gz") as f:
            arms.append([None if x is None else np.asarray(x) for x in json.load(f)])
    assert all(len(stream) == size for stream in arms)
    cv2.setNumThreads(1)
    outputs, weights = replay(frames, arms, k)
    a.output.mkdir(exist_ok=True, parents=True)
    for name, stream in outputs.items():
        with gzip.open(a.output / (name + "-poses.json.gz"), "wt") as f:
            json.dump([None if x is None else x.tolist() for x in stream], f)
    if a.dataset == "laval":
        truth, model = load_laval_reference(seq, size)
        mesh = sample_mesh_surface_points(model, num_samples=100000, seed=17)
    else:
        truth = load_ycb_gt_poses(seq, stems)
        mesh = load_obj_vertices(
            paths["ycb_root"] / "models" / YCB_SPEC_BY_ID[a.sequence].mesh_relpath
        )
    scores = {name: score(stream, truth, mesh) for name, stream in outputs.items()}
    scores["weights"] = weights
    (a.output / "score.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(
        a.sequence,
        a.mask,
        scores["equal"]["auc"],
        scores["measured"]["auc"],
        flush=True,
    )


if __name__ == "__main__":
    main()
