"""Check a fixed cross-gauge transform on subsequent measured observations before handoff."""

import argparse
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np
from PIL import Image
from live_initialization import DEV_SOURCES, OUT, digest, enrollment, raw
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references


def center(folder, index, obj_id, k):
    with Image.open(folder / f"{index:06d}.seg.png") as img:
        mask = cv2.erode(
            (np.asarray(img) == obj_id).astype(np.uint8), np.ones((3, 3), np.uint8)
        ).astype(bool)
    with Image.open(folder / f"{index:06d}.depth.png") as img:
        depth = np.rint(np.asarray(img, dtype=float) / 10)
    y, x = np.nonzero(mask & (depth >= 80) & (depth <= 4500))
    if len(y) < 16:
        return None
    return np.median(
        (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T)
        * depth[y, x, None]
        * 0.001,
        axis=0,
    )


def decide(folder, obj, a, b):
    settings = json.loads((folder / "_object_settings.json").read_bytes())[
        "exported_objects"
    ]
    (oid,) = [o["segmentation_class_id"] for o in settings if o["class"] == obj]
    camera = json.loads((folder / "_camera_settings.json").read_bytes())[
        "camera_settings"
    ][0]["intrinsic_settings"]
    k = np.array(
        [
            [camera["fx"], camera.get("s", 0), camera["cx"]],
            [0, camera["fy"], camera["cy"]],
            [0, 0, 1],
        ]
    )
    offset = None
    witness = []
    for i, (p, q) in enumerate(zip(a["poses"], b["poses"], strict=True)):
        # The first view of a switched stream never has a primary pose.
        if p is None or q is None or (point := center(folder, i, oid, k)) is None:
            offset = None
            witness = []
            continue
        p, q = np.array(p), np.array(q)
        if offset is not None:
            diff = (p @ offset) @ np.linalg.inv(q)
            deg = float(
                np.degrees(np.arccos(np.clip((np.trace(diff[:3, :3]) - 1) / 2, -1, 1)))
            )
            mm = float(
                1000 * np.linalg.norm(diff[:3, :3] @ point + diff[:3, 3] - point)
            )
            if deg <= 3 and mm <= 8:
                witness.append(dict(frame=i, angle_deg=deg, center_mm=mm))
                if len(witness) == 5:
                    return dict(frame=i, offset=offset.tolist(), witness=witness)
                continue
        offset = np.linalg.solve(p, q)
        witness = [dict(frame=i)]
    return None


def composed(a, b, decision):
    if decision is None:
        return b["poses"]
    i = decision["frame"] + 1
    offset = np.array(decision["offset"])
    return b["poses"][:i] + [
        (np.asarray(p) @ offset).tolist() if p is not None else None
        for p in a["poses"][i:]
    ]


def run(stage, cache, repo, models):
    cohort, _, plan = enrollment(repo)
    manifest = OUT / "manifest.json"
    tracks = json.loads(manifest.read_bytes())["tracks"]
    if {(r["condition"], r["scene"], r["object"]) for r in tracks} != {
        (c, *key) for c, keys in plan.items() for key in keys
    }:
        raise ValueError("incomplete experiment")
    evidence = OUT / "handoff-decisions.json"
    if stage == "score":
        frozen = json.loads(evidence.read_bytes())
        if frozen["manifest_sha256"] != digest(manifest):
            raise ValueError("changed enrollment")
        meshes = read_meshes(models, {r["object"] for r in tracks})
        true = {}
    decisions = {}
    results = []
    with tarfile.open(OUT / "trajectories.tar.gz") as ar:
        for r in tracks:
            c, s, o = r["condition"], r["scene"], r["object"]
            key = f"{c}/{s}/{o}"
            (folder,) = [
                cache / f / "data"
                for f in DEV_SOURCES
                if (cache / f / "data/inputs" / s).is_dir()
            ]
            a, b = [raw(ar, r[k]["member"], r[k]["sha256"]) for k in ("off", "on")]
            switched = r["choice"]["selected"] == "alternate"
            if stage == "collect":
                decisions[key] = (
                    decide(folder / "inputs" / s, o, a, b) if switched else None
                )
                continue
            decision = frozen["decisions"][key]
            trajectory = composed(a, b, decision)
            if s not in true:
                true[s] = read_references(folder / "truth" / s, b["frames"])
            mesh, h = meshes[o]
            if h != cohort[s, o]["model_sha256"]:
                raise ValueError("different mesh")
            record = dict(
                condition=c,
                scene=s,
                object=o,
                alternate_initialization=switched,
                handoff=None if decision is None else decision["frame"],
                retired_alternate_updates=0
                if decision is None
                else b["frames"] - 1 - decision["frame"],
            )
            for control, poses in (("selector", b["poses"]), ("primary", a["poses"])):
                record[control] = compare_track(
                    dict(control=poses, candidate=trajectory),
                    true[s][o],
                    r["first_visible"],
                    mesh,
                )
            results.append(record)
    if stage == "collect":
        evidence.write_text(
            json.dumps(
                dict(manifest_sha256=digest(manifest), decisions=decisions), indent=2
            )
            + "\n"
        )
        return
    summary = {}
    for c, keys in plan.items():
        for control in ("selector", "primary"):
            for gauge in ("primary", "common"):
                summary[f"{c}/{control}/{gauge}"] = publication_comparison(
                    [
                        (
                            r["scene"],
                            r["scene"],
                            r[control][gauge]["control"],
                            r[control][gauge]["candidate"],
                        )
                        for r in results
                        if r["condition"] == c and gauge in r[control]
                    ],
                    {(s, s) for s, _ in keys},
                )
    (OUT / "handoff-scores.json").write_text(
        json.dumps(
            dict(
                public_decisions_sha256=digest(evidence),
                summary=summary,
                tracks=results,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "score"))
    for k in ("cache", "repo", "models"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
