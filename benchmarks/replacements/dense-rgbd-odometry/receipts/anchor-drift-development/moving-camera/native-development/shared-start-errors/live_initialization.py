"""Collect and score paired natural and first-depth-dropout trials on open YCB-M."""

import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
from first_output_fallback import PC, locations, raw, rows
from pure_sensor_moving import DEV_SOURCES
from cache_dex_s0 import digest
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references
from transfer_three_trackers import wait_capacity

BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
SDK = "4016960e62241a87c8ebc289885b6102fde2cb0f"
ALTERNATE = "74e877a89acd4a8c0f0786b291bf281ee347a36c"
OUT = PC / "live-initialization"


def enrollment(repo):
    split = json.loads((repo / BENCH / "receipts/ycbm-scene-split.json").read_bytes())
    scenes = set(split["partitions"]["development"])
    cohort = {
        (r["scene"], r["object"]): r
        for r in rows()[1]
        if r["first_visible"] is not None
    }
    assert len(scenes) == 17 and len(cohort) == 93 and {s for s, _ in cohort} == scenes
    choices = json.loads((PC / "initialization-fallback/choices.json").read_bytes())[
        "moving"
    ]
    selected = {
        min(
            (k for k in cohort if k[0] == s),
            key=lambda k: hashlib.sha256("/".join(k).encode()).digest(),
        )
        for s in scenes
    }
    abstentions = {
        k for k in cohort if choices["/".join(k) + ".json.gz"]["pure_issued"] is False
    }
    assert len(abstentions) == 5
    return (
        cohort,
        choices,
        {"original": sorted(selected | abstentions), "drop-first": sorted(selected)},
    )


def perf(runs):
    elapsed = sum(r["stream_elapsed_s"] for r in runs)
    frames = sum(r["frames"] - r["first_visible"] for r in runs)
    updates = np.concatenate([r["update_ms"][1:] for r in runs])
    return dict(
        streams=len(runs),
        frames=frames,
        elapsed_s=elapsed,
        decode_to_pose_fps=frames / elapsed,
        first_observation_issued=sum(
            r["poses"][r["first_visible"]] is not None for r in runs
        ),
        ever_issued=sum(any(p is not None for p in r["poses"]) for r in runs),
        returned_postinitial_per_s=sum(
            sum(p is not None for p in r["poses"][r["first_visible"] + 1 :])
            for r in runs
        )
        / elapsed,
        update_p50_p95_ms=np.percentile(updates, [50, 95]).tolist(),
        cold_p50_p95_s=np.percentile(
            [r["cold_start_to_first_output_s"] for r in runs], [50, 95]
        ).tolist(),
        peak_rss_kib=max(r["peak_rss_kib"] for r in runs),
        sampled_peak_gpu_mib=max(r["gpu_usage"]["sampled_gpu_peak_mib"] for r in runs),
    )


def collect(cache, repo, alternate):
    for path, sha in ((repo, SDK), (alternate, ALTERNATE)):
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=path, text=True
            ).strip()
            != sha
        ):
            raise ValueError("worker checkout changed")
        subprocess.run(
            ["git", "diff", "--exit-code", "HEAD", "--", "benchmarks", "evidencescene"],
            cwd=path,
            check=True,
        )
    cohort, choices, plans = enrollment(repo)
    work = cache / "live-initialization" / SDK
    OUT.mkdir(exist_ok=True)
    worker = Path(__file__).with_name("initialization_worker.py").resolve()
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(repo), str(repo / BENCH), str(cache / "contact-landmarks/overlay")]
        ),
        OPENBLAS_NUM_THREADS="1",
    )
    records = []
    files = []
    hardware = set()
    with ExitStack() as stack:
        pure = stack.enter_context(tarfile.open(PC / "moving-17/trajectories.tar.gz"))
        expanded = locations(stack)
        for condition, plan in plans.items():
            for scene, obj in plan:
                key = (scene, obj)
                meta = cohort[key]
                name = "/".join(key) + ".json.gz"
                first = meta["first_visible"]
                (data,) = [
                    cache / f / "data/inputs"
                    for f in DEV_SOURCES
                    if (cache / f / "data/inputs" / scene).is_dir()
                ]
                historic = raw(pure, name, meta["pure_sha256"])
                owner = choices[name]["selected"]
                owner_raw = (
                    raw(expanded[name], "candidate/" + name, meta["expanded_sha256"])
                    if owner == "expanded"
                    else historic
                )
                order = (
                    ("on", "off")
                    if hashlib.sha256(name.encode()).digest()[0] % 2
                    else ("off", "on")
                )
                rec = dict(
                    condition=condition,
                    scene=scene,
                    object=obj,
                    first_visible=first,
                    order=order,
                )
                pair = {}
                for arm in order:
                    member = f"{condition}/{arm}/{name}"
                    path = work / member
                    if not path.exists():
                        wait_capacity()
                        subprocess.run(
                            [
                                sys.executable,
                                str(worker),
                                str(repo),
                                str(alternate),
                                str(data),
                                scene,
                                obj,
                                str(first),
                                arm,
                                condition,
                                str(path),
                            ],
                            cwd=repo,
                            env=env,
                            check=True,
                        )
                    d = json.loads(gzip.decompress(path.read_bytes()))
                    t = d["initialization_trial"]
                    if (
                        d["backend"] != "sdk-cuda"
                        or d["scene"] != scene
                        or d["object"] != obj
                        or d["first_visible"] != first
                        or d["frames"] != len(d["poses"])
                        or len(d["update_ms"]) != d["frames"] - first
                        or (t["arm"], t["condition"]) != (arm, condition)
                        or not d["gpu"]["uuid"]
                    ):
                        raise ValueError("incorrect worker return")
                    if arm == "on":
                        chosen = t["choice"]
                        if (
                            t["alternate_constructed"] != (not chosen["primary_issued"])
                            or chosen["source_hash"] != d["first_evidence_sha256"]
                        ):
                            raise ValueError("impossible selection")
                        for file, h in t.get("alternate_modules", {}).items():
                            if digest(alternate / "evidencescene/tracking" / file) != h:
                                raise ValueError("different secondary implementation")
                    if condition == "original":
                        expected = historic if arm == "off" else owner_raw
                        if (
                            d["decoded_inputs_sha256"]
                            != expected["decoded_inputs_sha256"]
                            or d["poses"] != expected["poses"]
                        ):
                            raise ValueError(
                                f"one-owner archival trajectory differs at {arm}/{name}"
                            )
                        if arm == "on" and chosen["selected"] != (
                            "alternate" if owner == "expanded" else "primary"
                        ):
                            raise ValueError("different owner from frozen selector")
                    pair[arm] = d
                    files.append((path, member))
                    rec[arm] = dict(member=member, sha256=digest(path))
                for field in (
                    "decoded_inputs_sha256",
                    "first_evidence_sha256",
                    "gpu",
                    "host_boot_sha256",
                ):
                    if pair["on"][field] != pair["off"][field]:
                        raise ValueError("unpaired inputs or hardware")
                if pair["on"]["initialization_trial"]["choice"]["primary_issued"] != (
                    pair["off"]["poses"][first] is not None
                ):
                    raise ValueError("incorrect primary issuance evidence")
                if (
                    pair["on"]["initialization_trial"]["choice"]["selected"]
                    == "primary"
                    and pair["on"]["poses"] != pair["off"]["poses"]
                ):
                    raise ValueError("selection changed the primary trajectory")
                hardware.add(
                    (pair["on"]["gpu"]["uuid"], pair["on"]["host_boot_sha256"])
                )
                rec["input_changed"] = (
                    pair["on"]["decoded_inputs_sha256"]
                    != historic["decoded_inputs_sha256"]
                )
                rec["choice"] = pair["on"]["initialization_trial"]["choice"]
                records.append(rec)
                print(
                    condition, len(records), name, rec["choice"]["selected"], flush=True
                )
    if len(hardware) != 1:
        raise ValueError("mixed hardware across development experiment")
    with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
        for p, n in files:
            ar.add(p, arcname=n)
    (OUT / "manifest.json").write_text(
        json.dumps(
            dict(sdk=SDK, alternate=ALTERNATE, driver=digest(worker), tracks=records),
            indent=2,
        )
        + "\n"
    )


def score(cache, repo, models):
    cohort, _, plan = enrollment(repo)
    records = json.loads((OUT / "manifest.json").read_bytes())["tracks"]
    if {(r["condition"], r["scene"], r["object"]) for r in records} != {
        (c, *k) for c, keys in plan.items() for k in keys
    }:
        raise ValueError("incomplete collection")
    inputs = json.loads((OUT / "input-audit.json").read_bytes())
    meshes = read_meshes(models, {r["object"] for r in records})
    refs = {}
    results = {}
    by_condition = {}
    with tarfile.open(OUT / "trajectories.tar.gz") as ar:
        for r in records:
            c, scene, obj = r["condition"], r["scene"], r["object"]
            a, b = [
                raw(ar, r[arm]["member"], r[arm]["sha256"]) for arm in ("off", "on")
            ]
            expected = inputs[f"{scene}/{obj}"]["hashes"][c]
            if (
                a["decoded_inputs_sha256"] != expected
                or b["decoded_inputs_sha256"] != expected
            ):
                raise ValueError("independent public input replay differs")
            if scene not in refs:
                (folder,) = [
                    cache / k / "data/truth" / scene
                    for k in DEV_SOURCES
                    if (cache / k / "data/inputs" / scene).is_dir()
                ]
                refs[scene] = read_references(folder, b["frames"])
            mesh, h = meshes[obj]
            if h != cohort[scene, obj]["model_sha256"]:
                raise ValueError("different reference geometry")
            r["score"] = compare_track(
                dict(control=a["poses"], candidate=b["poses"]),
                refs[scene][obj],
                r["first_visible"],
                mesh,
            )
            arms = by_condition.setdefault(c, {"off": [], "on": []})
            arms["off"].append(a)
            arms["on"].append(b)
    for c, arms in by_condition.items():
        rr = [r for r in records if r["condition"] == c]
        group = {}
        for gauge in ("primary", "common"):
            group[gauge] = publication_comparison(
                [
                    (
                        r["scene"],
                        r["scene"],
                        r["score"][gauge]["control"],
                        r["score"][gauge]["candidate"],
                    )
                    for r in rr
                    if gauge in r["score"]
                ],
                {(r["scene"], r["scene"]) for r in rr},
            )
        results[c] = dict(
            gauges=group, performance={k: perf(v) for k, v in arms.items()}
        )
    (OUT / "scores.json").write_text(
        json.dumps(dict(summary=results, tracks=records), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "score"))
    for k in ("cache", "repo", "alternate", "models"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    if a.stage == "collect":
        collect(a.cache, a.repo, a.alternate)
    else:
        from initialization_handoff import run as handoff

        handoff("collect", a.cache, a.repo, a.models)
        score(a.cache, a.repo, a.models)
        handoff("score", a.cache, a.repo, a.models)
