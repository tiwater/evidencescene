"""Verify composition of early-gauge handoff and omission recovery on five opened scenes."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from combined_dex_native import SDK
from initialization_transfer import roster, OUT as TRANSFER
from live_initialization import ALTERNATE, BENCH, PC, digest, perf, raw
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references
from transfer_three_trackers import wait_capacity
from verify_publication_references import check_moving_labels

OUT = PC / "combined-moving"
BASE = PC / "paired-native-handoff"


def run(stage, cache, repo, alternate, models):
    data, slots = roster(cache, repo)
    manifest = json.loads((BASE / "manifest.json").read_bytes())["tracks"]
    natural = json.loads((TRANSFER / "manifest.json").read_bytes())["tracks"]
    if any(
        [{k: r[k] for k in slots[0]} for r in x] != slots for x in (manifest, natural)
    ):
        raise ValueError("different natural roster")
    b = Path(__file__).resolve().parent
    worker = b / "combined_moving_worker.py"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(repo), str(repo / BENCH), str(cache / "contact-landmarks/overlay"))
        ),
        OPENBLAS_NUM_THREADS="1",
    )
    if stage == "collect":
        for root, rev in ((repo, SDK), (alternate, ALTERNATE)):
            if (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=root, text=True
                ).strip()
                != rev
            ):
                raise ValueError("wrong source")
            subprocess.run(
                [
                    "git",
                    "diff",
                    "--exit-code",
                    "HEAD",
                    "--",
                    "benchmarks",
                    "evidencescene",
                ],
                cwd=root,
                check=True,
            )
        files = []
        records = []
        with tarfile.open(BASE / "trajectories.tar.gz") as base:
            for r, earlier in zip(manifest, natural, strict=True):
                if r["first"] is None:
                    continue
                s, o = r["scene"], r["object"]
                name = f"{s}/{o}.json.gz"
                path = cache / "combined-moving" / SDK / name
                if not path.exists():
                    wait_capacity()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=path.parent) as t:
                        dest = Path(t) / "result.json.gz"
                        cmd = [
                            sys.executable,
                            worker,
                            repo,
                            alternate,
                            data / "inputs",
                            o,
                            dest,
                            s,
                        ]
                        with (Path(t) / "log").open("w+") as log:
                            p = subprocess.run(
                                cmd,
                                cwd=repo,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                            )
                            if p.returncode:
                                log.seek(0)
                                raise RuntimeError(log.read()[-1600:])
                        dest.replace(path)
                comp = json.loads(gzip.decompress(path.read_bytes()))
                ref = r["returns"]["handoff"]
                old = raw(base, ref["member"], ref["sha256"])
                if any(
                    old[k] != comp[k]
                    for k in (
                        "gpu",
                        "host_boot_sha256",
                        "first_visible",
                        "decoded_inputs_sha256",
                        "frames",
                        "object",
                        "scene",
                    )
                ):
                    raise ValueError("changed hardware or input")
                aux = comp["composed_sdk"]
                if aux["choice"] != earlier["choice"]:
                    raise ValueError("changed first-view ownership")
                h = earlier["handoff"]
                if bool(h) != bool(aux["handoff"]):
                    raise ValueError("missing or new gauge handoff")
                if h:
                    proof = aux["handoff"][0]
                    idx = [v["index"] for v in proof["observations"]]
                    if [x + r["first"] for x in idx] != [
                        v["frame"] for v in h["witness"]
                    ] or proof["primary_from_published"] != h["offset"]:
                        raise ValueError("incorrect live gauge transform")
                added = []
                for i, (x, y) in enumerate(
                    zip(old["poses"], comp["poses"], strict=True)
                ):
                    if x is not None and x != y:
                        raise ValueError("changed existing pose")
                    if x is None and y is not None:
                        added.append(i)
                if added != [g["frame"] + r["first"] for g in aux["gaps"]]:
                    raise ValueError("incorrect gap provenance")
                files.append((name, path))
                records.append(
                    dict(
                        scene=s, object=o, member=name, sha256=digest(path), added=added
                    )
                )
                print(len(files), name, len(added), flush=True)
        if len(files) != 26:
            raise ValueError("incomplete returned subset")
        OUT.mkdir(exist_ok=True)
        with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
            for name, path in files:
                ar.add(path, arcname=name)
        (OUT / "manifest.json").write_text(
            json.dumps(
                dict(
                    sdk=SDK,
                    alternate=ALTERNATE,
                    source_roster=digest(BASE / "manifest.json"),
                    worker_sha256=digest(worker),
                    shared_worker_sha256=digest(b / "combined_gap_worker.py"),
                    tracks=records,
                ),
                indent=2,
            )
            + "\n"
        )
        return
    checked = json.loads((BASE / "scores.json").read_bytes())
    original = repo / BENCH / "receipts/publication-e88bf9c/reference-assets.json"
    if digest(
        original
    ) != "b585a97e29e1fb4228724c4384b14f465c79e7939a779e640205b74ace9f5825" or any(
        digest(models.parent / f) != h
        for f, h in json.loads(original.read_bytes())["ycb_original"].items()
    ):
        raise ValueError("different reference assets")
    if (
        check_moving_labels(
            models.parent / "realsense_r200_annotations.tar.gz",
            data / "truth",
            {r["scene"]: r["frames"] for r in slots},
        )
        != checked["reference_hashes"]
    ):
        raise ValueError("different staged truth")
    live = {
        (r["scene"], r["object"]): r
        for r in json.loads((OUT / "manifest.json").read_bytes())["tracks"]
    }
    meshes = read_meshes(models, {o for s, o in live})
    truth = {}
    all_runs = []
    scores = []
    with (
        tarfile.open(BASE / "trajectories.tar.gz") as base,
        tarfile.open(OUT / "trajectories.tar.gz") as ar,
    ):
        if sorted(ar.getnames()) != sorted(v["member"] for v in live.values()):
            raise ValueError("invalid archive")
        for r in manifest:
            if r["first"] is None:
                continue
            s, o = r["scene"], r["object"]
            m = live[s, o]
            d = raw(ar, m["member"], m["sha256"])
            all_runs.append(d)
            if s not in truth:
                truth[s] = read_references(data / "truth" / s, r["frames"])
            row = dict(scene=s, object=o, added=m["added"])
            for arm, v in r["returns"].items():
                old = raw(base, v["member"], v["sha256"])
                row[arm] = compare_track(
                    dict(control=old["poses"], candidate=d["poses"]),
                    truth[s][o],
                    r["first"],
                    meshes[o][0],
                )
            scores.append(row)
    summary = {}
    for arm in ("handoff", "bundletrack", "bundletrack-online"):
        for g in ("primary", "common"):
            summary[arm + "/" + g] = publication_comparison(
                [
                    (
                        x["scene"],
                        x["scene"],
                        x[arm][g]["control"],
                        x[arm][g]["candidate"],
                    )
                    for x in scores
                    if g in x[arm]
                ],
                {(s, s) for s in truth},
            )
    (OUT / "scores.json").write_text(
        json.dumps(
            dict(summary=summary, performance=perf(all_runs), tracks=scores),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] not in ("collect", "score"):
        raise ValueError("unknown stage")
    run(sys.argv[1], *map(Path, sys.argv[2:]))
