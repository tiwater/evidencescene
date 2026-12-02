"""Verify the source-screening SDK against fixed serial outputs and repeat paired process timing."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np

from stationary_challenge import HERE, jobs
from verify_reachable_sdk import replay
from verify_stationary_sdk import bits
from cache_dex_s0 import digest
from changed_dex_errors import scoring_data
from score_transfer import full_score


def run(cache, work, out):
    previous = HERE / "reachable-sdk"
    serial = json.loads((previous / "verified.json").read_bytes())
    repos = dict(parent=Path("/home/hugh/tc/evidencescene-reachable-sources"),
                 trial=Path("/home/hugh/tc/evidencescene-screened-flow"))
    rev = {}
    for arm, pinned in (("parent", "74e877a"), ("trial", "9c24372")):
        git = ["git", "-C", str(repos[arm]), "rev-parse"]
        rev[arm] = subprocess.check_output([*git, pinned], text=True).strip()
        if rev[arm] != subprocess.check_output([*git, "HEAD"], text=True).strip():
            raise ValueError("source revision changed")
    by_stream = {(j[0], str(j[1])): j for j in jobs(cache)}
    rows = []
    meshes = {}
    out.mkdir(exist_ok=True, parents=True)
    with tarfile.open(previous / "trajectories.tar.gz") as archive:
        for old in sorted(serial["rows"], key=lambda r: not bool(r["resources"])):
            group, name, spec, folder, blob, sha, _, packet, _ = by_stream[old["group"], old["stream"]]
            stream = Path(group) / name
            original = archive.extractfile(str(Path("trial") / stream)).read()
            if hashlib.sha256(original).hexdigest() != old["sha256"] or hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError("source receipt mismatch")
            baseline = json.loads(gzip.decompress(original))
            raw = json.loads(gzip.decompress(blob))
            timing = {}
            for arm in old["order"]:
                observed, clocks = replay(cache, work, arm, repos[arm], rev[arm], group, name, folder, raw, packet)
                if arm == "parent" and any(bits(a) != bits(b) for a, b in zip(observed["poses"], baseline["poses"], strict=True)):
                    raise ValueError("serial control differs")
                if arm == "trial":
                    trial = observed
                if old["resources"]:
                    timing[arm] = dict(**clocks, stream_elapsed_s=observed["stream_elapsed_s"],
                                       rss_mib=observed["peak_rss_kib"] / 1024, gpu_mib=observed["gpu_usage"]["sampled_gpu_peak_mib"],
                                       update_ms_p50_p95=np.percentile(observed["update_ms"], [50, 95]).tolist())
            subject, session, camera, file = name.parts
            truth, mesh = scoring_data(cache, folder, subject, session, camera, int(file.split(".")[0]), trial["frames"], spec, meshes)
            changed = [i for i, (a, b) in enumerate(zip(trial["poses"], baseline["poses"], strict=True)) if bits(a) != bits(b)]
            rows.append(dict(group=group, stream=str(name), frames=trial["frames"], order=old["order"], resources=timing,
                             changed=changed, trial=full_score(trial["poses"], truth, mesh), parent=old["trial"],
                             sha256=digest(work / "actual/trial" / stream)))
            print(f"verified {len(rows)}/78 {stream} changed={changed}", flush=True)
            if len(rows) == 11:
                if not all(len(r["resources"]) == 2 for r in rows):
                    raise ValueError("paired workload incomplete")
                (work / "paired.json").write_text(json.dumps(rows, allow_nan=False))
    if len(rows) != 78 or sum(r["frames"] for r in rows) != 5656:
        raise ValueError("incomplete development roster")
    with tarfile.open(out / "trajectories.tar.gz", "w:gz") as archive:
        for row in rows:
            for tag in row["order"]:
                name = Path(tag) / row["group"] / row["stream"]
                archive.add(work / "actual" / name, arcname=str(name))
    (out / "verified.json").write_text(json.dumps(dict(revisions=rev, rows=rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "work", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
