"""Score the paired, isolated native and SDK workers on the five open recordings."""

import itertools
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from initialization_transfer import OUT as TRANSFER, roster
from live_initialization import BENCH, digest, perf, raw
from paired_native_handoff import MODES, OUT
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references
from verify_publication_references import check_moving_labels


def speed_ratio(scene_times, left, right):
    # All three arms decode the same frames. Their rate ratio is the inverse time ratio.
    times = np.array([[group[left], group[right]] for group in scene_times.values()])
    # Exactly enumerate the equally probable ordered resamples of five recordings.
    draws = np.array(list(itertools.product(range(len(times)), repeat=len(times))))
    totals = times[draws].sum(axis=1)
    interval = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5]).tolist()
    return dict(
        decoded_fps_ratio=times[:, 0].sum() / times[:, 1].sum(),
        recording_bootstrap_95pct=interval,
        recordings=len(times),
    )


def score(cache, repo, models):
    data, rows = roster(cache, repo)
    manifest = OUT / "manifest.json"
    records = json.loads(manifest.read_bytes())["tracks"]
    if [{k: r[k] for k in rows[0]} for r in records] != rows:
        raise ValueError("different roster")
    reference = repo / BENCH / "receipts/publication-e88bf9c/reference-assets.json"
    if (
        digest(reference)
        != "b585a97e29e1fb4228724c4384b14f465c79e7939a779e640205b74ace9f5825"
    ):
        raise ValueError("different reference lock")
    identity = json.loads(reference.read_bytes())["ycb_original"]
    if any(digest(models.parent / f) != h for f, h in identity.items()):
        raise ValueError("different original reference archive")
    counts = {r["scene"]: r["frames"] for r in rows}
    hashes = check_moving_labels(
        models.parent / "realsense_r200_annotations.tar.gz", data / "truth", counts
    )
    if hashes != json.loads((TRANSFER / "reference-hashes.json").read_bytes()):
        raise ValueError("staged truth changed")
    references = {s: read_references(data / "truth" / s, n) for s, n in counts.items()}
    meshes = read_meshes(
        models, {r["object"] for r in records if r["first"] is not None}
    )
    comparisons = [
        ("bundletrack", "handoff"),
        ("bundletrack-online", "handoff"),
        ("bundletrack", "bundletrack-online"),
    ]
    totals = {m: [] for m in MODES}
    scene_times = {s: dict.fromkeys(MODES, 0.0) for s in counts}
    scores = {left + "/" + right: [] for left, right in comparisons}
    differences = []
    with tarfile.open(OUT / "trajectories.tar.gz") as ar:
        expected = {x["member"] for r in records for x in r.get("returns", {}).values()}
        if len(expected) != 78 or sorted(ar.getnames()) != sorted(expected):
            raise ValueError("unexpected archive members")
        for r in records:
            if r["first"] is None:
                continue
            s, o, first = r["scene"], r["object"], r["first"]
            runs = {}
            for m in MODES:
                meta = r["returns"][m]
                d = raw(ar, meta["member"], meta["sha256"])
                if d["decoded_inputs_sha256"] != r["input_sha256"]:
                    raise ValueError("different registered observations")
                totals[m].append(d)
                scene_times[s][m] += d["stream_elapsed_s"]
                runs[m] = d["poses"]
            first_native, second_native = (runs[m] for m in MODES[:2])
            differences.append(
                dict(
                    scene=s,
                    object=o,
                    changed_issuance=sum(
                        (a is None) != (b is None)
                        for a, b in zip(first_native, second_native, strict=True)
                    ),
                    different_shared_matrices=sum(
                        a is not None and b is not None and a != b
                        for a, b in zip(first_native, second_native, strict=True)
                    ),
                )
            )
            truth = references[s][o]
            if truth[first] is None:
                raise ValueError("original first-view score unavailable")
            mesh, checksum = meshes[o]
            for left, right in comparisons:
                pair = compare_track(
                    dict(control=runs[left], candidate=runs[right]), truth, first, mesh
                )
                scores[left + "/" + right].append(
                    dict(scene=s, object=o, model_sha256=checksum, **pair)
                )
    paired = {}
    for left, right in comparisons:
        key = left + "/" + right
        grouped = scores[key]
        paired[key] = {
            g: publication_comparison(
                [
                    (r["scene"], r["scene"], r[g]["control"], r[g]["candidate"])
                    for r in grouped
                    if g in r
                ],
                {(s, s) for s in counts},
            )
            for g in ("primary", "common")
        }
        paired[key]["speed"] = speed_ratio(scene_times, left, right)
    (OUT / "scores.json").write_text(
        json.dumps(
            dict(
                manifest_sha256=digest(manifest),
                reference_hashes=hashes,
                performance={k: perf(v) for k, v in totals.items()},
                scene_wall_seconds=scene_times,
                paired=paired,
                native_mode_differences=differences,
                tracks=scores,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
