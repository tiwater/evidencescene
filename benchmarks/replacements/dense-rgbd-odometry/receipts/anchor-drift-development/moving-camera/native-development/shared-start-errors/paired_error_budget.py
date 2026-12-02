"""Partition recording-balanced development AUC differences into coverage, rotation, and center errors."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data
from grasped_gap_profile import read
from score_metric_challenges import HERE
from score_transfer import full_score


def components(poses, truth, mesh, expected):
    poses = [polar_so3(p) for p in poses]
    verified = dex_frames(poses, truth, mesh, expected)
    centered = mesh - mesh.mean(axis=0)
    for idx, row in verified.items():
        if "add_mm" not in row:
            continue
        motion = poses[idx] @ np.linalg.inv(poses[0])
        delta = (motion[:3, :3] @ truth[0][:3, :3] - truth[idx][:3, :3]) @ centered.T
        angle_only = float(np.linalg.norm(delta, axis=0).mean())
        missing_center_loss = min(1., 10 * angle_only)
        missing_rotation_loss = min(1., row["center_mm"] / 100)
        total = 1 - row["credit"]
        # Average each component's marginal contribution under both orders of correction.
        row["center_auc_cost"] = (total - missing_center_loss + missing_rotation_loss) / 2
        row["angular_auc_cost"] = (total - missing_rotation_loss + missing_center_loss) / 2
    return verified


def inputs(full_panel):
    if full_panel:
        source = DEV / "reachable-development"
        prior = json.loads((source / "dex.json").read_bytes())
        rows = {"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r): r for r in prior["rows"]}
        expected = prior["results"]["all"]["native_t4"]["recording_mean_paired_auc_gain"]
        return rows, source / "dex-trajectories.tar.gz", "", expected
    source = DEV / "reciprocal-fresh/reachable-sdk"
    prior = json.loads((HERE / "expanded-source-grasped/scores.json").read_bytes())
    native = {r["stream"]: r["native"] for r in prior["rows"]}
    rows = {r["stream"]: dict(sha256=r["sha256"], candidate=r["trial"], native_t4=native[r["stream"]])
            for r in json.loads((source / "verified.json").read_bytes())["rows"] if r["group"] == "opened"}
    expected = prior["summary"]["all16"]["native"]["recording_mean_paired_auc_gain"]
    return rows, source / "trajectories.tar.gz", "trial/opened/", expected


def evaluate(cache, full_panel=False):
    index, archive, prefix, expected = inputs(full_panel)
    counts = Counter(tuple(name.split("/")[:2]) for name in index)
    tracks, meshes = [], {}
    with tarfile.open(archive) as sdk_archive:
        for suffix, data in COHORTS.items():
            dev = DEV / "dex-development"
            lock = json.loads((dev / ("local-dex-pairs-e88bf9c" + suffix) / "archived-native-accuracy.json").read_bytes())
            folder = dev / lock["native_receipt"]
            with tarfile.open(folder / "paired-tracks.tar.gz") as native_archive:
                for r in json.loads((folder / "rows.json").read_bytes()):
                    member = "{subject}/{session}/{camera}/{target}.json.gz".format_map(r)
                    if member not in index:
                        continue
                    sdk = read(sdk_archive, prefix + member, index[member]["sha256"])
                    native = read(native_archive, "results/control/{subject}--{session}--{camera}/{target}.json.gz".format_map(r),
                                  r["trajectory_sha256"]["bundletrack"])
                    if not sdk["decoded_inputs_sha256"] == native["decoded_inputs_sha256"] == r["observation_sha256"]:
                        raise ValueError("input digest differs")
                    truth, mesh = scoring_data(cache, data, r["subject"], r["session"], r["camera"], r["target"], sdk["frames"], r, meshes)
                    scored = []
                    for worker, claimed in ((sdk, index[member]["candidate"]), (native, index[member]["native_t4"])):
                        report = full_score(worker["poses"], truth, mesh)
                        if any(abs(report[k] - claimed[k]) > 1e-8 for k in ("denominator", "published", "auc", "over90")):
                            raise ValueError("worker score differs from published development result")
                        scored.append(components(worker["poses"], truth, mesh, report))
                    first, second = scored
                    weight = 1 / (len(counts) * counts[r["subject"], r["session"]] * len(first))
                    frames = []
                    for i, a in first.items():
                        b = second[i]
                        key = ("both" if "add_mm" in b else "sdk_only") if "add_mm" in a else ("native_only" if "add_mm" in b else "neither")
                        frames.append(dict(frame=i, status=key, delta=a["credit"]-b["credit"], sdk=a, native=b))
                    track = dict(stream=member, weight_per_frame=weight, frames=frames)
                    if full_panel:
                        track.update(grasped=index[member]["grasped"], sdk_initialized=sdk["poses"][0] is not None,
                                     native_initialized=native["poses"][0] is not None)
                    tracks.append(track)
    totals = defaultdict(lambda: dict(frames=0, native_advantage=0., sdk_advantage=0., center_delta=0., angular_delta=0.))
    for t in tracks:
        for f in t["frames"]:
            row = totals[f["status"]]
            w = t["weight_per_frame"]
            row["frames"] += 1
            row["native_advantage"] += w * max(-f["delta"], 0)
            row["sdk_advantage"] += w * max(f["delta"], 0)
            if f["status"] == "both":
                for column, loss in (("center_delta", "center_auc_cost"), ("angular_delta", "angular_auc_cost")):
                    row[column] += w * (f["native"][loss] - f["sdk"][loss])
    combined = sum(r["sdk_advantage"] - r["native_advantage"] for r in totals.values())
    shared = totals["both"]
    if (len(index) != (202 if full_panel else 48) or len(tracks) != len(index) or
        {t["stream"] for t in tracks} != set(index) or abs(combined - expected) > 1e-8 or
        abs(shared["sdk_advantage"] - shared["native_advantage"] - shared["angular_delta"] - shared["center_delta"]) > 1e-8):
        raise ValueError("attribution fails to reproduce the recording-balanced score")
    return dict(summary=totals, tracks=tracks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--full-panel", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.cache, args.full_panel)
    print(json.dumps(result, allow_nan=False))
