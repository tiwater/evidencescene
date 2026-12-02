"""Assess the re-entry change on completed opened trajectories using original DexYCB meshes and annotations."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import yaml
from assess import HERE, full_score, sha
from publication_comparison import publication_comparison
from score_dex_pair import MODELS
from transfer_reentry import COHORTS, REVISION


def scoring_data(cache, folder, subject, session, cam, obj, frames, comp, meshes):
    shard = cache / folder / "data" / subject / (session + ".tar")
    if sha(shard) != comp["action_sha256"]:
        raise ValueError("different scoring annotations")
    model = cache / folder / "models" / MODELS[obj - 1] / "points.xyz"
    if model not in meshes:
        meshes[model] = (sha(model), np.loadtxt(model))
    digest, mesh = meshes[model]
    if digest != comp["model_sha256"]:
        raise ValueError("different scoring geometry")
    truth = []
    with tarfile.open(shard) as tf:
        index = yaml.safe_load(tf.extractfile("meta.yml"))["ycb_ids"].index(obj)
        for i in range(frames):
            with np.load(
                io.BytesIO(tf.extractfile(f"{cam}/labels_{i:06d}.npz").read()),
                allow_pickle=False,
            ) as labs:
                pose = labs["pose_y"][index]
            truth.append(
                np.vstack([pose, [0, 0, 0, 1]]) if pose.any() else None
            )
    return truth, mesh


def evaluate(cache, work, revision=REVISION, grasped_only=False):
    scores = []
    dev = HERE.parent / "dex-development"
    paths = {
        str(p.relative_to(work / "trajectories"))
        for p in (work / "trajectories").glob("*/*/*/*.json.gz")
    }
    required = 48 if grasped_only else 202
    if len(paths) != required:
        raise ValueError(f"expected the complete {required}-track development panel")
    meshes = {}
    for suffix, folder in COHORTS.items():
        receipt = dev / ("local-dex-pairs-e88bf9c" + suffix)
        native_dir = json.loads(
            (receipt / "archived-native-accuracy.json").read_bytes()
        )["native_receipt"]
        native_rows = json.loads((dev / native_dir / "rows.json").read_bytes())
        native = {
            (r["subject"], r["session"], r["camera"], r["target"]): r
            for r in native_rows
        }
        for slot in json.loads((receipt / "summary.json").read_bytes())["rows"]:
            if grasped_only and not slot["grasped"]:
                continue
            subject, session, cam, obj = (
                slot[k] for k in ("subject", "session", "camera", "target")
            )
            if subject not in ("20200709-subject-01", "20200813-subject-02"):
                raise ValueError("development subjects only")
            name = f"{subject}/{session}/{cam}/{obj}.json.gz"
            paths.remove(name)
            file = work / "trajectories" / name
            raw = json.loads(gzip.decompress(file.read_bytes()))
            comp = native[(subject, session, cam, obj)]
            if (
                raw["decoded_inputs_sha256"] != comp["observation_sha256"]
                or raw["target"] != obj
            ):
                raise ValueError("different development observation")
            truth, mesh = scoring_data(
                cache, folder, subject, session, cam, obj, raw["frames"], comp, meshes
            )
            new = full_score(raw["poses"], truth, mesh)
            baseline = {
                k: slot["candidate"][k]
                for k in ("auc", "denominator", "published", "over90")
            }
            scores.append(
                {
                    "subject": subject,
                    "recording": session,
                    "camera": cam,
                    "target": obj,
                    "grasped": slot["grasped"],
                    "sha256": sha(file),
                    "candidate": new,
                    "baseline": baseline,
                    "native_t4": comp["bundletrack"],
                }
            )
    if paths:
        raise ValueError("unexpected development artifacts")
    tables = {}
    for part, rows in (
        ("all", scores),
        ("grasped", [r for r in scores if r["grasped"]]),
    ):
        if grasped_only and part == "all":
            continue
        expected = {(r["subject"], r["recording"]) for r in rows}
        tables[part] = {
            arm: publication_comparison(
                ((r["subject"], r["recording"], r[arm], r["candidate"]) for r in rows),
                expected,
            )
            for arm in ("baseline", "native_t4")
        }
    return {
        "development_subjects": 2,
        "candidate": revision,
        "rows": scores,
        "results": tables,
    }


def archive_trajectories(work, scores, output):
    with (
        output.open("wb") as stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for row in scores["rows"]:
            name = "{subject}/{recording}/{camera}/{target}.json.gz".format_map(row)
            blob = (work / "trajectories" / name).read_bytes()
            if hashlib.sha256(blob).hexdigest() != row["sha256"]:
                raise ValueError(f"trajectory changed after scoring: {name}")
            entry = tarfile.TarInfo(name)
            entry.size = len(blob)
            archive.addfile(entry, io.BytesIO(blob))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--grasped-only", action="store_true")
    args = parser.parse_args()
    results = evaluate(args.cache, args.work, args.revision, args.grasped_only)
    if args.archive:
        archive_trajectories(args.work, results, args.archive)
    print(json.dumps(results, indent=2, allow_nan=False))
