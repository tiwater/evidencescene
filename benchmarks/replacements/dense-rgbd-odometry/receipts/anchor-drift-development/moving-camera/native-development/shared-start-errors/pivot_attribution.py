"""Test a constant pivot-offset explanation on alternating opened DexYCB observations."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data

HERE = Path(__file__).resolve().parent


def fit_offset(motions, errors, indices, basis):
    if not indices:
        return np.zeros(3), []
    a = np.concatenate([(motions[i][:3, :3] - np.eye(3)) @ basis for i in indices])
    b = -np.concatenate([errors[i] for i in indices])
    solution, _, _, singles = np.linalg.lstsq(a, b, rcond=None)
    return basis @ solution, singles.tolist()


def evaluate_track(raw, truth, mesh, expected):
    poses = [polar_so3(p) for p in raw["poses"]]
    check = dex_frames(poses, truth, mesh, expected)
    held = [i for i in check if i % 2]
    first = mesh @ truth[0][:3, :3].T + truth[0][:3, 3]
    center = first.mean(axis=0)
    motions, residuals, centroid_errors = {}, {}, {}
    for i, row in check.items():
        if "add_mm" not in row:
            continue
        motion = poses[i] @ np.linalg.inv(poses[0])
        residual = first @ motion[:3, :3].T + motion[:3, 3] - (mesh @ truth[i][:3, :3].T + truth[i][:3, 3])
        motions[i], residuals[i], centroid_errors[i] = motion, residual, residual.mean(axis=0)
        if abs(np.linalg.norm(residual, axis=1).mean() * 1000 - row["add_mm"]) > 1e-6:
            raise ValueError("reference frame mismatch")
    train = [i for i in motions if i % 2 == 0]
    methods = {}
    for method, basis in (("issued", np.zeros((3, 1))), ("viewing_ray", center[:, None] / np.linalg.norm(center)), ("xyz", np.eye(3))):
        offset, spectrum = fit_offset(motions, centroid_errors, train, basis)
        observed = [i for i in held if i in motions]
        add, centers = [], []
        for i in observed:
            delta = residuals[i] + (motions[i][:3, :3] - np.eye(3)) @ offset
            add.append(np.linalg.norm(delta, axis=1).mean())
            centers.append(np.linalg.norm(delta.mean(axis=0)))
        methods[method] = dict(offset_m=offset.tolist(), singular_values=spectrum,
                               odd_auc=float(np.maximum(0, 1 - 10*np.array(add)).sum() / len(held)),
                               odd_mean_add_mm=1000*float(np.mean(add)) if add else None,
                               odd_mean_center_mm=1000*float(np.mean(centers)) if centers else None)
    return dict(fit=len(train), held_labeled=len(held), held_published=len(observed), methods=methods)


def evaluate(cache):
    meta = {}
    for suffix, folder in COHORTS.items():
        root = DEV / "dex-development"
        lock = json.loads((root / ("local-dex-pairs-e88bf9c" + suffix) / "archived-native-accuracy.json").read_bytes())
        for row in json.loads((root / lock["native_receipt"] / "rows.json").read_bytes()):
            meta["{subject}/{session}/{camera}/{target}.json.gz".format_map(row)] = folder, row
    panel = HERE / "dex-grasped"
    scores = json.loads((panel / "grasped.json").read_bytes())
    results, meshes = [], {}
    with tarfile.open(panel / "grasped-trajectories.tar.gz") as packets:
        for slot in scores["rows"]:
            name = "{subject}/{recording}/{camera}/{target}.json.gz".format_map(slot)
            blob = packets.extractfile(name).read()
            folder, row = meta[name]
            raw = json.loads(gzip.decompress(blob))
            if hashlib.sha256(blob).hexdigest() != slot["sha256"] or raw["decoded_inputs_sha256"] != row["observation_sha256"]:
                raise ValueError("different scored trajectory or observations")
            truth, mesh = scoring_data(cache, folder, row["subject"], row["session"], row["camera"], row["target"], raw["frames"], row, meshes)
            result = evaluate_track(raw, truth, mesh, slot["candidate"])
            results.append(dict(stream=name, **result))
    if len(results) != 48:
        raise ValueError("incomplete opened grasped panel")
    return dict(revision=scores["candidate"], tracks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
