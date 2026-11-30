"""Compare relative rotation over fixed frame intervals on the paired Laval replays."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from pose_error_components import ROOT, default_paths, load_laval_reference, read_rows


def angle_errors(rotations, truth, starts, ends):
    motion = rotations[ends] @ rotations[starts].transpose(0, 2, 1)
    reference = truth[ends] @ truth[starts].transpose(0, 2, 1)
    cosine = (np.einsum("nij,nij->n", motion, reference) - 1) / 2
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def compare(scene):
    folder = ROOT / "colab-laval-paired" / scene
    scores = json.loads((folder / "paired-score.json").read_bytes())
    valid = []
    tracks = {}
    for arm in ("edge-cuda", "bundletrack"):
        raw = gzip.decompress((folder / (arm + "-poses.json.gz")).read_bytes())
        if hashlib.sha256(raw).hexdigest() != scores["arms"][arm]["resource"]["poses_sha256"]:
            raise ValueError(f"trajectory checksum mismatch for {scene}/{arm}")
        poses = read_rows(json.loads(raw))
        valid.append([p is not None for p in poses])
        tracks[arm] = np.array([p[:3, :3] if p is not None else np.full((3, 3), np.nan) for p in poses])
    paired = np.logical_and(*valid)
    reference, _ = load_laval_reference(default_paths()["laval_root"] / scene, len(paired))
    truth = np.asarray(reference)[:, :3, :3]
    result = {}
    for interval in (1, 5, 20, 50):
        starts = np.flatnonzero(paired[:-interval] & paired[interval:])
        ends = starts + interval
        result[interval] = {"paired_intervals": len(starts), "median_rotation_error_deg": {
            arm: float(np.median(angle_errors(rotations, truth, starts, ends)))
            for arm, rotations in tracks.items()
        }}
    return result


if __name__ == "__main__":
    print(json.dumps({s: compare(s) for s in ("clock-hard", "clock-full", "cookiejar")}, indent=2))
