"""Transfer the fixed opt-in SDK to every opened moving-camera recording."""

import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

import numpy as np

from changed_dex_errors import DEV, dex_frames
from first_output_fallback import PC, raw, rows
from live_gap_bearings import BENCH, REVISION, WEIGHTS, digest
from pure_sensor_moving import DEV_SOURCES
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references
from transfer_three_trackers import wait_capacity

OUT = PC / "live-gap-moving"


def run(stage, cache, repo, weights, models):
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        != REVISION
        or digest(weights) != WEIGHTS
    ):
        raise ValueError("unexpected SDK or weights")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "evidencescene", "benchmarks"],
        cwd=repo,
        check=True,
    )
    work = cache / "live-gap-moving" / REVISION
    enrolled = rows()[1]
    scenes = set(
        json.loads((repo / BENCH / "receipts/ycbm-scene-split.json").read_bytes())[
            "partitions"
        ]["development"]
    )
    if (
        len(enrolled) != 357
        or len(scenes) != 17
        or {r["scene"] for r in enrolled} != scenes
    ):
        raise ValueError("incomplete open moving-camera roster")
    if stage == "score":
        meshes = read_meshes(
            models, {r["object"] for r in enrolled if r.get("model_sha256")}
        )
        roots = json.loads((PC.parent / "ycbm-native-ten.json").read_bytes())["tracks"]
        native = {(r["scene"], r["object"]): r for r in roots}
    negative = False
    refs, native_archives, summary = {}, {}, {}
    tracks, artifacts = [], []
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVIDENCESCENE_")}
    env.update(
        PYTHONPATH=str(repo),
        EVIDENCESCENE_GAP_FLOW_WEIGHTS=str(weights),
        OPENBLAS_NUM_THREADS="1",
    )
    with ExitStack() as stack:
        originals = stack.enter_context(
            tarfile.open(PC / "moving-17/trajectories.tar.gz")
        )
        for r in enrolled:
            scene, obj, first = r["scene"], r["object"], r["first_visible"]
            name = f"{scene}/{obj}.json.gz"
            record = dict(
                stream=name,
                scene=scene,
                object=obj,
                first_visible=first,
                replayed=False,
            )
            tracks.append(record)
            if first is None:
                continue
            (data,) = [
                cache / d / "data"
                for d in DEV_SOURCES
                if (cache / d / "data/inputs" / scene).is_dir()
            ]
            base = raw(originals, name, r["pure_sha256"])
            start = next(
                (i for i, p in enumerate(base["poses"]) if p is not None), None
            )
            eligible = start is not None and any(
                p is None for p in base["poses"][start + 1 :]
            )
            replay = eligible or (not negative and start is not None)
            record.update(
                replayed=replay, eligible=eligible, source_sha256=r["pure_sha256"]
            )
            trial = base
            if replay:
                if not eligible:
                    negative = True
                dest = work / name
                if stage == "collect" and not dest.exists():
                    wait_capacity()
                    subprocess.run(
                        [
                            sys.executable,
                            str(repo / BENCH / "ycbm_validation.py"),
                            "--development-group",
                            re.sub(r"_[a-z]+$", "", scene),
                            "run",
                            str(data / "inputs"),
                            str(work),
                            "--scene",
                            scene,
                            "--target",
                            obj,
                            "--backend",
                            "sdk-cuda",
                            "--measure-resources",
                        ],
                        check=True,
                        cwd=repo,
                        env=env,
                    )
                trial = json.loads(gzip.decompress(dest.read_bytes()))
                if (
                    trial["implementation"].get("gap_flow_weights_sha256") != WEIGHTS
                    or any(
                        trial[k] != base[k]
                        for k in (
                            "scene",
                            "object",
                            "frames",
                            "first_visible",
                            "decoded_inputs_sha256",
                        )
                    )
                    or any(
                        trial["implementation"]["python_sources"][p.name] != digest(p)
                        for p in (repo / "evidencescene/tracking").glob("*.py")
                    )
                ):
                    raise ValueError(f"different SDK or input {name}")
                compared = list(zip(base["poses"], trial["poses"], strict=True))
                if any(p is not None and p != q for p, q in compared):
                    raise ValueError(f"primary matrix changed at {name}")
                record.update(
                    sha256=digest(dest),
                    added=[
                        i
                        for i, (p, q) in enumerate(compared)
                        if p is None and q is not None
                    ],
                )
                if not eligible and record["added"]:
                    raise ValueError("gap-free control changed")
                artifacts.append((dest, name))
            if stage == "collect" or not r.get("model_sha256"):
                continue
            if scene not in refs:
                refs[scene] = read_references(data / "truth" / scene, trial["frames"])
            mesh, sha = meshes[obj]
            if sha != r["model_sha256"]:
                raise ValueError("different scoring mesh")
            truth = refs[scene][obj]
            record["pure"] = compare_track(
                dict(control=base["poses"], candidate=trial["poses"]),
                truth,
                first,
                mesh,
            )
            if (
                record["pure"]["primary"]["control"]
                != r["pure_vs_expanded"]["primary"]["candidate"]
            ):
                raise ValueError(f"first-visible-gauge baseline differs {name}")
            if record.get("added"):
                record["added_frame_scores"] = {}
                for gauge, anchor in (
                    ("primary", first),
                    ("common", record["pure"]["shared_anchor"]),
                ):
                    if anchor is None or gauge not in record["pure"]:
                        continue
                    metric = record["pure"][gauge]["candidate"]
                    if not metric["denominator"]:
                        continue
                    poses = [
                        np.asarray(p) if p is not None else None
                        for p in trial["poses"][anchor:]
                    ]
                    frames = dex_frames(poses, truth[anchor:], mesh, metric)
                    record["added_frame_scores"][gauge] = {
                        str(i): frames.get(i - anchor) for i in record["added"]
                    }
            if (scene, obj) in native:
                if scene not in native_archives:
                    native_archives[scene] = stack.enter_context(
                        tarfile.open(
                            DEV
                            / "matched-t4/integrated-all-open"
                            / scene
                            / "control-tracks.tar.gz"
                        )
                    )
                control = raw(
                    native_archives[scene],
                    obj + ".json.gz",
                    native[scene, obj]["control_sha256"],
                )
                if control["decoded_inputs_sha256"] != trial["decoded_inputs_sha256"]:
                    raise ValueError("native used different observations")
                record["native"] = compare_track(
                    dict(control=control["poses"], candidate=trial["poses"]),
                    truth,
                    first,
                    mesh,
                )
    OUT.mkdir(exist_ok=True)
    if stage == "collect":
        with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
            for p, n in artifacts:
                ar.add(p, arcname=n)
        (OUT / "manifest.json").write_text(
            json.dumps(dict(revision=REVISION, tracks=tracks), indent=2) + "\n"
        )
        return
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    if [
        {
            k: v
            for k, v in r.items()
            if k not in ("pure", "native", "added_frame_scores")
        }
        for r in tracks
    ] != manifest["tracks"]:
        raise ValueError("returns changed after collection")
    for arm in ("pure", "native"):
        expected = scenes if arm == "pure" else {s for s, _ in native}
        for gauge in ("primary", "common"):
            group = [
                (
                    r["scene"],
                    r["scene"],
                    r[arm][gauge]["control"],
                    r[arm][gauge]["candidate"],
                )
                for r in tracks
                if gauge in r.get(arm, {})
            ]
            summary[f"{arm}_{gauge}"] = publication_comparison(
                group, {(s, s) for s in expected}
            )
    (OUT / "scores.json").write_text(
        json.dumps(dict(tracks=tracks, summary=summary), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "score"))
    for name in ("cache", "repo", "weights", "models"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
