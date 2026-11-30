"""Measure physical motion and a frozen stationary-pose diagnostic on development clips."""

import argparse
import io
import json
from pathlib import Path
from statistics import mean
import tarfile

import numpy as np
import yaml

from cache_dex_development import CAMERAS, SOURCES
from cache_dex_s0 import digest
from score_dex_pair import MODELS


def diagnose_action(path, models):
    rows = []
    with tarfile.open(path) as source:
        meta = yaml.safe_load(source.extractfile("meta.yml"))
        targets = meta["ycb_ids"]
        for camera in CAMERAS:
            frames = []
            for i in range(meta["num_frames"]):
                raw = source.extractfile(f"{camera}/labels_{i:06d}.npz").read()
                with np.load(io.BytesIO(raw), allow_pickle=False) as label:
                    frames.append(label["pose_y"].astype(float))
            for slot, target in enumerate(targets):
                samples = [frame[slot] for frame in frames]
                row = dict(session=path.stem, camera=camera, target=target,
                           grasped=(slot == meta["ycb_grasp_ind"]))
                first = samples[0]
                valid = [x for x in samples[1:] if x.any()]
                row.update(annotated=len(valid), initial_reference=bool(first.any()))
                if valid and first.any():
                    vertices = np.loadtxt(models / MODELS[target - 1] / "points.xyz")
                    initial = vertices @ first[:,:3].T + first[:,3]
                    add, angles, travel = [], [], []
                    for ref in valid:
                        current = vertices @ ref[:,:3].T + ref[:,3]
                        add.append(np.linalg.norm(initial-current, axis=1).mean())
                        travel.append(np.linalg.norm((current-initial).mean(axis=0)))
                        cosine = (np.trace(first[:,:3].T @ ref[:,:3])-1)/2
                        angles.append(np.degrees(np.arccos(np.clip(cosine,-1.,1.))))
                    row.update(stationary_auc=float(np.maximum(0,1-10*np.array(add)).mean()),
                               max_rotation_deg=max(angles), max_centroid_travel_m=max(travel))
                rows.append(row)
    return rows


def run(data, models):
    rows = []
    for subject in sorted(SOURCES):
        folder = data / subject
        manifest = json.loads((folder / "manifest.json").read_text())
        if tuple(manifest["cameras"]) != CAMERAS or len(manifest["actions"]) != 2:
            raise ValueError("unexpected development roster")
        for session, checksum in manifest["actions"].items():
            action = folder / (session + ".tar")
            if digest(action) != checksum:
                raise ValueError("development action checksum mismatch")
            rows.extend(dict(subject=subject, **r) for r in diagnose_action(action, models))
    summary = {}
    for label, selected in (("all",rows),("grasped",[r for r in rows if r["grasped"]]),
                            ("other",[r for r in rows if not r["grasped"]])):
        measured = [r for r in selected if "stationary_auc" in r]
        summary[label] = dict(registered=len(selected), scorable=len(measured),
                              stationary_track_mean_auc=mean(r["stationary_auc"] for r in measured) if measured else None,
                              median_track_max_rotation_deg=float(np.median([r["max_rotation_deg"] for r in measured])) if measured else None,
                              median_track_max_centroid_travel_m=float(np.median([r["max_centroid_travel_m"] for r in measured])) if measured else None)
    return dict(diagnostic="constant pose in the first-frame gauge", summaries=summary, tracks=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "models", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.data,args.models),indent=2,allow_nan=False)+"\n")
