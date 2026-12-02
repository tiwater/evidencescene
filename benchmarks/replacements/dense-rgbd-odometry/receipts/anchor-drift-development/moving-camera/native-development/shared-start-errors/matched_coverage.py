"""Decompose the paired development AUC difference by which trackers returned a pose."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import gzip
from itertools import groupby
import json
from pathlib import Path
from statistics import mean, median
import tarfile

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data
from first_output_fallback import PC, raw, rows
from transfer_origin_checks import roster


def transfer_panel(cache, stack):
    folder = PC / "transfer-three-trackers"
    scores = json.loads((folder / "scores.json").read_bytes())
    references = {r["stream"]: r for r in json.loads((PC / "origin-check-transfer/scores.json").read_bytes())["tracks"]}
    matched = {r["stream"]: r for r in scores["tracks"] if "native" in r}
    archives = {arm: stack.enter_context(tarfile.open(folder / filename)) for arm, filename in
                (("pure", "matched-pure-trajectories.tar.gz"), ("native", "native-trajectories.tar.gz"))}
    for cohort, clip, target, name in roster(cache):
        if name in matched:
            r = matched[name]
            sources = {arm: raw(archive, name, r[arm + "_sha256"]) for arm, archive in archives.items()}
            yield name, cohort, references[name], sources, r, r["decoded_inputs_sha256"]


def original_panel(cache, stack):
    index = {r["stream"]: r for r in rows()[0]}
    pure = {}
    for filename in ("pure-sensor-170.tar.gz", "additional-trajectories.tar.gz"):
        archive = stack.enter_context(tarfile.open(PC / filename))
        pure.update({name: archive for name in archive.getnames()})
    dev = DEV / "dex-development"
    for suffix, cohort in COHORTS.items():
        lock = json.loads((dev / ("local-dex-pairs-e88bf9c" + suffix) / "archived-native-accuracy.json").read_bytes())
        root = dev / lock["native_receipt"]
        archive = stack.enter_context(tarfile.open(root / "paired-tracks.tar.gz"))
        for meta in json.loads((root / "rows.json").read_bytes()):
            name = "{subject}/{session}/{camera}/{target}.json.gz".format_map(meta)
            entry = index[name]
            member = "results/control/{subject}--{session}--{camera}/{target}.json.gz".format_map(meta)
            sources = dict(pure=raw(pure[name], name, entry["pure_sensor_sha256"]),
                           native=raw(archive, member, meta["trajectory_sha256"]["bundletrack"]))
            yield name, cohort, meta, sources, dict(pure=entry["pure_sensor"], native=entry["native"]), entry["observation_sha256"]


def evaluate(cache, panel):
    groups = ("both", "pure_only", "native_only", "neither")
    meshes, streams, episodes = {}, {}, []
    all_frames = defaultdict(list)
    recording = defaultdict(list)
    with ExitStack() as stack:
        for name, cohort, reference, sources, scores, decoded in panel(cache, stack):
            if name in streams:
                raise ValueError(f"duplicate track {name}")
            subject, session, camera, obj = name.split("/")
            truth, mesh = scoring_data(cache, cohort, subject, session, camera, int(obj.split(".")[0]),
                                       sources["pure"]["frames"], reference, meshes)
            arm_frames = {}
            for arm, result in sources.items():
                if result["decoded_inputs_sha256"] != decoded:
                    raise ValueError(f"input mismatch at {name}")
                poses = [polar_so3(p) for p in result["poses"]]
                arm_frames[arm] = dex_frames(poses, truth, mesh, scores[arm])
            if arm_frames["pure"].keys() != arm_frames["native"].keys():
                raise ValueError(f"denominator differs at {name}")
            frames = []
            for i, p in arm_frames["pure"].items():
                n = arm_frames["native"][i]
                present = ("add_mm" in p, "add_mm" in n)
                group = {(True, True): "both", (True, False): "pure_only",
                         (False, True): "native_only", (False, False): "neither"}[present]
                row = dict(frame=i, group=group, pure=p, native=n, delta=p["credit"] - n["credit"])
                all_frames[group].append(row)
                frames.append(row)
            recording[session].append({g: sum(f["delta"] for f in frames if f["group"] == g)
                                           / len(frames) for g in groups})
            streams[name] = frames
            exclusive = [f for f in frames if f["group"] in ("pure_only", "native_only")]
            for (_, group), part in groupby(enumerate(exclusive), lambda item: (item[1]["frame"]-item[0], item[1]["group"])):
                run = [item[1] for item in part]
                arm = group.removesuffix("_only")
                episodes.append(dict(stream=name, arm=arm, start=run[0]["frame"], end=run[-1]["frame"],
                                     count=len(run), mean_credit=mean(f[arm]["credit"] for f in run),
                                     median_add_mm=median(f[arm]["add_mm"] for f in run),
                                     median_angle_deg=median(f[arm]["angle_deg"] for f in run)))
    if len(streams) != (30 if panel is transfer_panel else 202):
        raise ValueError("incomplete matched roster")
    contributions = {g: mean(mean(track[g] for track in tracks) for tracks in recording.values()) for g in groups}
    if panel is transfer_panel:
        summary = json.loads((PC / "transfer-three-trackers/scores.json").read_bytes())["summary"]["native_matched_pure_vs_native"]
    else:
        summary = json.loads((PC / "all-202.json").read_bytes())["summary"]["all202"]["pure_sensor_minus_native"]
    expected = summary["recording_mean_paired_auc_gain"]
    if abs(sum(contributions.values()) - expected) > 1e-9:
        raise ValueError("decomposition does not reproduce paired AUC")
    return dict(frames_by_group={g: len(all_frames[g]) for g in groups},
                recording_mean_auc_contributions=contributions, exclusive_runs=sorted(episodes, key=lambda r: -r["count"]),
                tracks=streams)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.cache, original_panel if args.original else transfer_panel)
    args.output.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    for field in ("frames_by_group", "recording_mean_auc_contributions"):
        print(field, result[field])
    print("longest exclusive interval", result["exclusive_runs"][0])
