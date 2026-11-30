"""Reproduce first-visible scores and measure relative tracking from the first shared pose."""

import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from audit_development_poses import independent_score
from publication_comparison import publication_comparison
from qualify import polar_so3


def score_from_anchor(poses, truth, anchor, mesh):
    if not any(p is not None for p in truth[anchor + 1 :]):
        return dict(auc=None, denominator=0, published=0, over90=0)
    return independent_score(poses[anchor:], truth[anchor:], mesh)


def compare_track(trajectories, truth, first, mesh):
    arms = ("control", "candidate")
    primary = {a: score_from_anchor(trajectories[a], truth, first, mesh) for a in arms}
    common = next(
        (
            i
            for i in range(first, len(truth))
            if truth[i] is not None
            and all(trajectories[a][i] is not None for a in arms)
        ),
        None,
    )
    result = dict(
        primary=primary,
        shared_anchor=common,
        raw_postinitial={
            a: sum(v is not None for v in trajectories[a][first + 1 :]) for a in arms
        },
    )
    if common is None:
        result.update(
            status="no_shared_anchor",
            omitted_labeled_frames=primary["control"]["denominator"],
        )
        return result
    scores = {a: score_from_anchor(trajectories[a], truth, common, mesh) for a in arms}
    result.update(
        status="scored" if scores["control"]["denominator"] else "no_subsequent_labels",
        common=scores,
        omitted_labeled_frames=primary["control"]["denominator"]
        - scores["control"]["denominator"],
    )
    return result


def read_references(folder, frames):
    names = {}
    for i in range(frames):
        objects = json.loads((folder / f"{i:06d}.json").read_bytes())["objects"]
        for item in objects:
            name = item["class"]
            track = names.setdefault(name, [None] * frames)
            if track[i] is not None:
                raise ValueError(f"duplicate reference at {folder}/{i}/{name}")
            transform = np.asarray(
                item["pose_transform_permuted"], dtype=float
            ).T.copy()
            transform[:3, :3] = transform[:3, :3] @ [[0, 0, 1], [1, 0, 0], [0, -1, 0]]
            transform[:3, 3] /= 100
            track[i] = polar_so3(transform)
    return names


def read_meshes(path, names):
    meshes = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            parts = member.name.split("/")
            if (
                len(parts) == 4
                and parts[0] == "ycb_models_aligned_cm"
                and parts[1] in names
                and parts[2:] == ["google_16k", "textured.obj"]
            ):
                raw = archive.extractfile(member).read()
                vertices = np.array(
                    [v.split()[1:4] for v in raw.splitlines() if v.startswith(b"v ")],
                    dtype=float,
                )
                meshes[parts[1]] = (vertices / 100, hashlib.sha256(raw).hexdigest())
    if meshes.keys() != names:
        raise ValueError(f"missing reference meshes {names - meshes.keys()}")
    return meshes


def score_scene(folder, original, rows, meshes):
    scene = folder.name
    settings = json.loads(
        (original / "inputs" / scene / "_object_settings.json").read_bytes()
    )
    expected = {obj["class"] for obj in settings["exported_objects"]}
    if len(rows) != len(expected) or {r["object"] for r in rows} != expected:
        raise ValueError(f"incomplete registered roster in {scene}")
    counts = {r["frames"] for r in rows}
    if len(counts) != 1:
        raise ValueError(f"frame count differs across objects in {scene}")
    refs = read_references(original / "truth" / scene, counts.pop())
    records = []
    with ExitStack() as stack:
        packs = {
            arm: stack.enter_context(tarfile.open(folder / f"{arm}-tracks.tar.gz"))
            for arm in ("candidate", "control")
            if (folder / f"{arm}-tracks.tar.gz").exists()
        }
        for row in rows:
            name, first = row["object"], row["first_visible"]
            filename = name + ".json.gz"
            record = dict(scene=scene, object=name, first_visible=first)
            records.append(record)
            runs = {}
            for arm, backend in (("control", "bundletrack"), ("candidate", "sdk-cuda")):
                raw = (
                    packs[arm].extractfile(filename).read()
                    if arm in packs
                    else (folder / arm / scene / filename).read_bytes()
                )
                if hashlib.sha256(raw).hexdigest() != row[arm + "_sha256"]:
                    raise ValueError(
                        f"trajectory digest mismatch on {scene}/{name}/{arm}"
                    )
                run = runs[arm] = json.loads(gzip.decompress(raw))
                if (
                    run["backend"],
                    run["first_visible"],
                    run["object"],
                    run["scene"],
                    len(run["poses"]),
                ) != (backend, first, name, scene, row["frames"]):
                    raise ValueError(
                        f"invalid trajectory metadata at {scene}/{name}/{arm}"
                    )
            for k in ("decoded_inputs_sha256", "host_boot_sha256", "gpu"):
                if runs["control"].get(k) != runs["candidate"].get(k):
                    raise ValueError(f"unpaired {k} at {scene}/{name}")
            if first is None or row.get("status") == "missing_initial_reference":
                record.update(status=row["status"])
                continue
            mesh, identity = meshes[name]
            if identity != row["model_sha256"]:
                raise ValueError(f"mesh mismatch on {name}")
            poses = {arm: run["poses"] for arm, run in runs.items()}
            result = compare_track(poses, refs[name], first, mesh)
            for arm, primary in result["primary"].items():
                for field, value in primary.items():
                    previous = row[arm][field]
                    equal = (
                        np.isclose(previous, value, rtol=0, atol=1e-9)
                        if field == "auc" and previous is not None and value is not None
                        else previous == value
                    )
                    if not equal:
                        raise ValueError(
                            f"primary score changed on {scene}/{name}/{arm}/{field}"
                        )
                if (
                    result["raw_postinitial"][arm]
                    != row[arm]["raw_postinitial_returns"]
                ):
                    raise ValueError(
                        f"raw output count changed on {scene}/{name}/{arm}"
                    )
            record.update(result)
    return records


def report(receipts, scenes, sources, models):
    registrations = {
        s: json.loads((receipts / s / "paired-score.json").read_bytes()) for s in scenes
    }
    names = {
        r["object"]
        for rows in registrations.values()
        for r in rows
        if r.get("model_sha256")
    }
    meshes = read_meshes(models, names)
    records = []
    for scene in scenes:
        (original,) = [p for p in sources if (p / "truth" / scene).is_dir()]
        records.extend(
            score_scene(receipts / scene, original, registrations[scene], meshes)
        )
    result = dict(registered=len(records), tracks=records)
    wanted = [(s, s) for s in scenes]
    for alignment in ("primary", "common"):
        tracks = [
            (r["scene"], r["scene"], r[alignment]["control"], r[alignment]["candidate"])
            for r in records
            if alignment in r
        ]
        result[alignment] = publication_comparison(tracks, wanted)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    args = parser.parse_args()
    if len(args.scene) != len(set(args.scene)):
        parser.error("duplicate recording")
    result = report(args.receipts, args.scene, args.source, args.models)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
