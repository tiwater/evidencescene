"""Compare same-stream gauge agreement to annotated physical pose and retained precision."""

import gzip
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from initialization_transfer import OUT as TRANSFER
from live_gauge_handoff import OUT as MEASURED
from live_initialization import DEV_SOURCES, OUT, digest, raw
from publication_comparison import publication_comparison
from score_ycbm_common_start import read_meshes, read_references


def errors(poses, truth, first, mesh):
    initial = np.linalg.inv(poses[first])
    origin = truth[first] @ np.vstack((mesh.T, np.ones(len(mesh))))
    results = []
    for i, p in enumerate(poses):
        if i < first or truth[i] is None or p is None:
            results.append(None)
            continue
        predicted = np.asarray(p) @ initial @ truth[first]
        angle = np.degrees(
            np.arccos(
                np.clip(
                    (np.trace(predicted[:3, :3].T @ truth[i][:3, :3]) - 1) / 2, -1, 1
                )
            )
        )
        delta = (np.asarray(p) @ initial)[:3] @ origin - (
            truth[i][:3, :3] @ mesh.T + truth[i][:3, 3, None]
        )
        results.append(
            dict(
                rotation_deg=float(angle),
                add_mm=float(np.linalg.norm(delta, axis=0).mean() * 1000),
            )
        )
    return results


def summary(rows):
    out = {}
    for name in ("keep", "handoff"):
        for phase in ("verification", "first_later_pose", "later"):
            values = []
            for r in rows:
                seq = r[name]
                if phase == "verification":
                    values.append(seq[r["verification"]])
                else:
                    valid = [p for p in seq[r["verification"] + 1 :] if p is not None]
                    values.extend(valid[:1] if phase == "first_later_pose" else valid)
            values = [p for p in values if p is not None]
            mm = [p["add_mm"] for p in values]
            deg = [p["rotation_deg"] for p in values]
            out[name + "/" + phase] = dict(
                issued=len(mm),
                add_mm_p50_max=np.percentile(mm, [50, 100]).tolist(),
                rotation_deg_p50_max=np.percentile(deg, [50, 100]).tolist(),
                over15=sum(x > 15 for x in deg),
                over45=sum(x > 45 for x in deg),
                over90=sum(x > 90 for x in deg),
            )
    return out


def post_score(predictions, truth, anchor):
    labeled = [i for i in range(anchor + 1, len(truth)) if truth[i] is not None]
    issued = [predictions[i] for i in labeled if predictions[i] is not None]
    return dict(
        auc=sum(max(0.0, 1.0 - p["add_mm"] / 100) for p in issued) / len(labeled),
        denominator=len(labeled),
        published=len(issued),
        over90=sum(p["rotation_deg"] > 90 for p in issued),
    )


def audit(cache, models):
    measured = json.loads((MEASURED / "measurements.json").read_bytes())["tracks"]
    live = {r["member"]: r for r in measured}
    manifest = json.loads((OUT / "handoff-decisions.json").read_bytes())
    if manifest["manifest_sha256"] != digest(OUT / "manifest.json"):
        raise ValueError("different selector evidence")
    records = []
    truth = {}
    meshes = {}
    for partition, source in (("development", OUT), ("transfer", TRANSFER)):
        rows = [
            r
            for r in json.loads((source / "manifest.json").read_bytes())["tracks"]
            if r.get("choice", {}).get("selected") == "alternate"
        ]
        meshes.update(read_meshes(models, {r["object"] for r in rows}))
        with (
            tarfile.open(source / "trajectories.tar.gz") as ar,
            tarfile.open(MEASURED / "trajectories.tar.gz") as handoffs,
        ):
            for r in rows:
                s, o = r["scene"], r["object"]
                c = r.get("condition", "original")
                tag = c + "/" + s + "/" + o
                d = (
                    manifest["decisions"][tag]
                    if partition == "development"
                    else r["handoff"]
                )
                if d is None:
                    raise ValueError("alternate retained through stream")
                info = live[partition + "/" + tag + ".json.gz"]
                keep = raw(ar, r["on"]["member"], r["on"]["sha256"])
                handed = raw(handoffs, info["member"], info["sha256"])
                i = d["frame"]
                first = keep["first_visible"]
                if keep["poses"][: i + 1] != handed["poses"][: i + 1]:
                    raise ValueError("changed pre-handoff outputs")
                if s not in truth:
                    folder = (
                        cache / "ag-r200-init/ycbm-data/truth" / s
                        if partition == "transfer"
                        else next(
                            cache / k / "data/truth" / s
                            for k in DEV_SOURCES
                            if (cache / k / "data/inputs" / s).is_dir()
                        )
                    )
                    truth[s] = read_references(folder, keep["frames"])
                pointset, sha = meshes[o]
                records.append(
                    dict(
                        panel=partition + "/" + c,
                        scene=s,
                        object=o,
                        verification=i,
                        first=first,
                        source=keep.get("initial_geometry_evidence", {}).get("source"),
                        model_sha256=sha,
                        witness=d["witness"],
                        **{
                            k: errors(run["poses"], truth[s][o], first, pointset)
                            for k, run in (("keep", keep), ("handoff", handed))
                        },
                    )
                )
                track = records[-1]
                # A new gauge cancels every physical error accumulated through frame i.
                for name, run in (("handoff", handed), ("keep", keep)):
                    anchored = errors(run["poses"], truth[s][o], i, pointset)
                    track[name + "_oracle"] = dict(
                        original=post_score(track[name], truth[s][o], i),
                        reanchored=post_score(anchored, truth[s][o], i),
                    )
    groups = {
        k: summary([r for r in records if r["panel"] == k])
        for k in sorted({r["panel"] for r in records})
    }
    for panel, group in groups.items():
        selected = [r for r in records if r["panel"] == panel]
        for name in ("handoff", "keep"):
            pairs = [
                (
                    r["scene"],
                    r["scene"],
                    r[name + "_oracle"]["original"],
                    r[name + "_oracle"]["reanchored"],
                )
                for r in selected
            ]
            group[name + "/oracle_reanchor"] = publication_comparison(
                pairs, {(r["scene"], r["scene"]) for r in selected}
            )
    out = dict(
        measurements_sha256=digest(MEASURED / "measurements.json"),
        groups=groups,
        tracks=records,
    )
    (MEASURED / "witness-errors.json.gz").write_bytes(
        gzip.compress(
            json.dumps(out, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
    for k, g in groups.items():
        print(k, g["handoff/verification"], g["handoff/later"], flush=True)


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
