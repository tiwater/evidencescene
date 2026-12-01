"""Run the fixed initializer on all targets in five previously used natural YCB-M recordings."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from cache_dex_s0 import digest
from first_output_fallback import raw
from initialization_handoff import composed, decide
from live_initialization import BENCH, SDK, ALTERNATE, PC, perf
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references
from transfer_three_trackers import wait_capacity
from ycbm_validation import observation_identities

OUT = PC / "initialization-natural-transfer"


def roster(cache, repo):
    split = json.loads((repo / BENCH / "receipts/ycbm-scene-split.json").read_bytes())
    groups = split["partitions"]
    scenes = sorted(groups["opened"] + groups["validation"])
    if len(scenes) != 5 or set(scenes) & set(
        groups["reserved_test"] + groups["development"]
    ):
        raise ValueError("wrong natural transfer split")
    data = cache / "ag-r200-init/ycbm-data"
    records = []
    for scene in scenes:
        n = split["frame_counts"][scene]
        for obj, (first, sha) in sorted(
            observation_identities(data / "inputs" / scene, n).items()
        ):
            records.append(
                dict(scene=scene, object=obj, first=first, input_sha256=sha, frames=n)
            )
    if len(records) != 105:
        raise ValueError("missing registered slots")
    return data, records


def collect(cache, repo, alternate):
    for root, rev in ((repo, SDK), (alternate, ALTERNATE)):
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            != rev
        ):
            raise ValueError("wrong worker")
        subprocess.run(
            ["git", "diff", "--exit-code", "HEAD", "--", "benchmarks", "evidencescene"],
            cwd=root,
            check=True,
        )
    data, records = roster(cache, repo)
    OUT.mkdir(exist_ok=True)
    work = cache / "initialization-natural-transfer" / SDK
    script = Path(__file__).with_name("initialization_worker.py").resolve()
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(repo), str(repo / BENCH), str(cache / "contact-landmarks/overlay"))
        ),
        OPENBLAS_NUM_THREADS="1",
    )
    files = []
    boots = set()
    for r in records:
        scene, obj, first = (r[k] for k in ("scene", "object", "first"))
        if first is None:
            continue
        name = f"{scene}/{obj}.json.gz"
        order = (
            ["on", "off"]
            if hashlib.sha256(name.encode()).digest()[0] % 2
            else ["off", "on"]
        )
        r["order"] = order
        arms = {}
        for arm in order:
            member = f"{arm}/{name}"
            path = work / member
            if not path.exists():
                wait_capacity()
                subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        str(repo),
                        str(alternate),
                        str(data / "inputs"),
                        scene,
                        obj,
                        str(first),
                        arm,
                        "original",
                        str(path),
                        "--previously-opened",
                    ],
                    cwd=repo,
                    env=env,
                    check=True,
                )
            d = json.loads(gzip.decompress(path.read_bytes()))
            t = d["initialization_trial"]
            if (
                d["decoded_inputs_sha256"] != r["input_sha256"]
                or d["first_visible"] != first
                or d["frames"] != r["frames"]
                or d["scene"] != scene
                or d["object"] != obj
                or t["arm"] != arm
                or len(d["poses"]) != r["frames"]
                or d["backend"] != "sdk-cuda"
                or not d["gpu"]["uuid"]
                or len(d["update_ms"]) != r["frames"] - first
            ):
                raise ValueError("unmatched registered return")
            for f, h in t.get("alternate_modules", {}).items():
                if digest(alternate / "evidencescene/tracking" / f) != h:
                    raise ValueError("different alternate")
            arms[arm] = d
            files.append((path, member))
            r[arm] = dict(member=member, sha256=digest(path))
        a, b = arms["off"], arms["on"]
        choice = b["initialization_trial"]["choice"]
        if (
            choice["source_hash"] != a["first_evidence_sha256"]
            or a["first_evidence_sha256"] != b["first_evidence_sha256"]
            or choice["primary_issued"] != (a["poses"][first] is not None)
            or a["gpu"] != b["gpu"]
            or a["host_boot_sha256"] != b["host_boot_sha256"]
            or (choice["selected"] == "primary" and a["poses"] != b["poses"])
        ):
            raise ValueError("changed primary trajectory or different devices")
        boots.add((a["gpu"]["uuid"], a["host_boot_sha256"]))
        r["choice"] = choice
        r["handoff"] = (
            decide(data / "inputs" / scene, obj, a, b)
            if choice["selected"] == "alternate"
            else None
        )
        print(scene, obj, choice["selected"], flush=True)
    if len(boots) != 1:
        raise ValueError("different device or boot")
    with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
        for p, n in files:
            ar.add(p, arcname=n)
    (OUT / "manifest.json").write_text(
        json.dumps(
            dict(
                sdk=SDK,
                alternate=ALTERNATE,
                driver_sha256=digest(script),
                tracks=records,
            ),
            indent=2,
        )
        + "\n"
    )


def score(cache, repo, models):
    data, roster_rows = roster(cache, repo)
    records = json.loads((OUT / "manifest.json").read_bytes())["tracks"]
    if [
        {k: r[k] for k in ("scene", "object", "first", "input_sha256", "frames")}
        for r in records
    ] != roster_rows:
        raise ValueError("different enrollment")
    meshes = read_meshes(
        models, {r["object"] for r in records if r["first"] is not None}
    )
    from verify_publication_references import check_moving_labels

    reference_manifest = (
        repo / BENCH / "receipts/publication-e88bf9c/reference-assets.json"
    )
    if (
        digest(reference_manifest)
        != "b585a97e29e1fb4228724c4384b14f465c79e7939a779e640205b74ace9f5825"
    ):
        raise ValueError("different official reference manifest")
    originals = json.loads(reference_manifest.read_bytes())["ycb_original"]
    if any(
        digest(models.parent / filename) != checksum
        for filename, checksum in originals.items()
    ):
        raise ValueError("different official references")
    hashes = check_moving_labels(
        models.parent / "realsense_r200_annotations.tar.gz",
        data / "truth",
        {r["scene"]: r["frames"] for r in records},
    )
    (OUT / "reference-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    truth = {}
    groups = {"off": [], "on": []}
    with tarfile.open(OUT / "trajectories.tar.gz") as ar:
        for r in records:
            first = r["first"]
            s = r["scene"]
            o = r["object"]
            if first is None:
                continue
            if s not in truth:
                truth[s] = read_references(data / "truth" / s, r["frames"])
            a, b = [
                raw(ar, r[arm]["member"], r[arm]["sha256"]) for arm in ("off", "on")
            ]
            groups["off"].append(a)
            groups["on"].append(b)
            if truth[s][o][first] is None:
                r["status"] = "missing_initial_reference"
                continue
            mesh, h = meshes[o]
            r["model_sha256"] = h
            route = composed(a, b, r["handoff"])
            for key, left, right in (
                ("selector", a["poses"], b["poses"]),
                ("handoff", b["poses"], route),
            ):
                r[key + "_score"] = compare_track(
                    dict(control=left, candidate=right), truth[s][o], first, mesh
                )
    summary = {}
    for key in ("selector", "handoff"):
        for gauge in ("primary", "common"):
            pairs = [
                (
                    r["scene"],
                    r["scene"],
                    r[key + "_score"][gauge]["control"],
                    r[key + "_score"][gauge]["candidate"],
                )
                for r in records
                if gauge in r.get(key + "_score", {})
            ]
            summary[f"{key}/{gauge}"] = publication_comparison(
                pairs, {(r["scene"], r["scene"]) for r in records}
            )
    (OUT / "scores.json").write_text(
        json.dumps(
            dict(
                tracks=records,
                summary=summary,
                performance={k: perf(rr) for k, rr in groups.items()},
            ),
            indent=2,
            allow_nan=False,
        )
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
        score(a.cache, a.repo, a.models)
