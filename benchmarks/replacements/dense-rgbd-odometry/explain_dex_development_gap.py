"""Separate the paired development ADD-AUC difference into pose error and coverage."""
import argparse
import gzip
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import yaml

from cache_dex_s0 import digest
from score_dex_pair import MODELS, polar_so3


def explain(row, data, returned):
    action = data / "data" / row["subject"] / (row["session"] + ".tar")
    model = data / "models" / MODELS[row["target"] - 1] / "points.xyz"
    if digest(action) != row["action_sha256"] or digest(model) != row["model_sha256"]:
        raise ValueError("original reference or mesh changed")
    vertices = np.loadtxt(model)
    stream_id = "--".join(row[key] for key in ("subject", "session", "camera"))
    streams = []
    for arm, tag in (("sdk-cuda", "candidate"), ("bundletrack", "control")):
        p = returned / tag / stream_id / (str(row["target"]) + ".json.gz")
        if digest(p) != row["trajectory_sha256"][arm]:
            raise ValueError("trajectory changed")
        with gzip.open(p) as f:
            streams.append([polar_so3(pose) for pose in json.load(f)["poses"]])
    n = row["frames"]
    if any(len(stream) != n for stream in streams):
        raise ValueError("incomplete trajectory")
    counts = dict(both=0, sdk_only=0, native_only=0, neither=0)
    groups = {(True, True): "both", (True, False): "sdk_only",
              (False, True): "native_only", (False, False): "neither"}
    effects = dict.fromkeys(counts, 0.0)
    with tarfile.open(action, "r:") as archive:
        slot = yaml.safe_load(archive.extractfile("meta.yml"))["ycb_ids"].index(row["target"])
        for i in range(n):
            member = f"{row['camera']}/labels_{i:06d}.npz"
            with np.load(io.BytesIO(archive.extractfile(member).read()), allow_pickle=False) as labels:
                pose = labels["pose_y"][slot]
            if not pose.any():
                if i == 0:
                    raise ValueError("scored track lacks initial reference")
                continue
            truth = np.vstack((pose, [0, 0, 0, 1]))
            if i == 0:
                gauges = [np.linalg.inv(s[0]) @ truth if s[0] is not None else None for s in streams]
                continue
            credit = []
            for stream, gauge in zip(streams, gauges, strict=True):
                if stream[i] is None or gauge is None:
                    credit.append(None)
                else:
                    diff = stream[i] @ gauge - truth
                    add = np.linalg.norm(vertices @ diff[:3, :3].T + diff[:3, 3], axis=1).mean()
                    credit.append(max(0.0, 1.0 - add / 0.1))
            sdk, native = credit
            visibility = (sdk is not None, native is not None)
            group = groups[visibility]
            counts[group] += 1
            effects[group] += (sdk or 0.0) - (native or 0.0)
    denominator = sum(counts.values())
    if denominator != row["annotated_after_initial"]:
        raise ValueError("reference denominator differs")
    for k in effects:
        effects[k] /= denominator
    if abs(sum(effects.values()) - (row["sdk-cuda"]["auc"] - row["bundletrack"]["auc"])) > 1e-8:
        raise ValueError("decomposition does not reproduce original paired AUC")
    return {**{k: row[k] for k in ("subject", "session", "camera", "target", "grasp_target")},
            "frames": counts, "auc_difference": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rows", "data", "returned", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = json.loads(args.rows.read_text())
    if any(r["subject"].split("-")[-1] not in {"01", "02"} for r in rows):
        raise ValueError("expected development subjects")
    records = [explain(r, args.data, args.returned) for r in rows if r["status"] == "scored"]
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
