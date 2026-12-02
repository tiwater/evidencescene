"""Score a complete registered DexYCB development cohort or one complete recording."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import tarfile

import yaml

from publication_comparison import publication_comparison, stream_performance
from score_dex_pair import score_pair


def report(rows):
    result = {}
    for name, group in (("all", rows), ("grasped", [r for r in rows if r["grasp_target"]])):
        scored = [r for r in group if r["status"] == "scored"]
        section = dict(registered=len(group), scored=len(scored), paired=publication_comparison(
            ((r["subject"], r["session"], r["bundletrack"], r["sdk-cuda"]) for r in scored),
            {(r["subject"], r["session"]) for r in group},
        ))
        for arm in ("sdk-cuda", "bundletrack"):
            usage = [r["runtime"][arm] for r in group]
            section[arm] = dict(
                track_mean_auc=mean(r[arm]["auc"] for r in scored) if scored else None,
                stream=stream_performance(usage, sum(r[arm]["published"] for r in scored)),
                max_rss_kib=max(r["peak_rss_kib"] for r in usage),
                max_sampled_gpu_mib=max(r["sampled_gpu_peak_mib"] for r in usage),
            )
        result[name] = section
    return result


def evaluate(data, calibration, results, session=None, original_native_rows=None):
    plan = json.loads((data / "plan.json").read_text())
    manifests = [json.loads(p.read_text()) for p in sorted((data / "data").glob("*/manifest.json"))]
    expected = {(m["subject"], action, camera) for m in manifests for action in m["actions"] for camera in m["cameras"]}
    keys = [(clip["subject"], clip["session"], clip["camera"]) for clip in plan]
    if len(keys) != len(expected) or set(keys) != expected or len(keys) != 8:
        raise ValueError("plan does not cover the registered four two-camera actions")
    original = {}
    if original_native_rows is not None:
        for row in json.loads(original_native_rows.read_text()):
            name = (row["subject"], row["session"], row["camera"], row["target"])
            if name in original:
                raise ValueError("duplicate native trajectory in archived rows")
            original[name] = row["trajectory_sha256"]["bundletrack"]
        roster = {(s, a, c, t) for (s,a,c), clip in zip(keys, plan, strict=True) for t in clip["objects"]}
        if original.keys() != roster:
            raise ValueError("archived native roster differs from this cohort")
    rows, devices, boots, implementations = [], set(), set(), {}
    for clip, key in zip(plan, keys, strict=True):
        subject, action, camera = key
        if session is not None and action != session:
            continue
        shard = data / "data" / subject / (action + ".tar")
        with tarfile.open(shard, "r:") as source:
            meta = yaml.safe_load(source.extractfile("meta.yml"))
        if clip["objects"] != meta["ycb_ids"] or clip["frames"] != meta["num_frames"]:
            raise ValueError("target roster or frame count differs from publisher metadata")
        for target in clip["objects"]:
            group = "--".join(key)
            hashes = json.loads((results / "pairs" / group / f"{target}.json").read_text())
            files = []
            for side, arm in (("candidate", "sdk-cuda"), ("control", "bundletrack")):
                path = results / side / group / f"{target}.json.gz"
                packed = path.read_bytes()
                if hashlib.sha256(packed).hexdigest() != hashes[side]:
                    raise ValueError(f"returned trajectory digest mismatch for {path}")
                receipt = json.loads(gzip.decompress(packed))
                if receipt["target"] != target or receipt["backend"] != arm:
                    raise ValueError(f"unexpected worker for {path}")
                devices.add(receipt["gpu"]["uuid"])
                boots.add(receipt["host_boot_sha256"])
                if implementations.setdefault(arm, receipt["implementation"]) != receipt["implementation"]:
                    raise ValueError(f"implementation changed within the cohort for {arm}")
                files.append(path)
            row = score_pair(shard, calibration, camera, data / "models", files, "bundletrack",
                             archived_native_sha256=original.get((*key, target)))
            rows.append(dict(row, subject=subject))
    if not rows or len(devices) != 1 or len(boots) != 1:
        raise ValueError("comparison needs complete results on one device and boot")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "calibration", "results", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--session", help="score both registered cameras and every target of this recording")
    parser.add_argument("--original-native-rows", type=Path, help="verify each reused native trajectory against the original scored cohort")
    args = parser.parse_args()
    rows = evaluate(args.data, args.calibration, args.results, args.session, args.original_native_rows)
    out = args.output / ("recording-" + args.session) if args.session else args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("rows", rows), ("summary", report(rows))):
        target = out / (name + ".json")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        tmp.replace(target)
    print(f"scored {len(rows)} paired tracks", flush=True)
