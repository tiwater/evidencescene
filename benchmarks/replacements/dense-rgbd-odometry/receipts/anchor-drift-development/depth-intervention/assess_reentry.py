"""Score the independent re-entry check on four original streams and four oracle stress conditions."""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from assess import BENCH, CASES, HERE, full_score, sha
from audit_local_sdk_identity import expected_sources

REVISION = "f07b531"
STRESS = {
    ("20200813_154808", "836212060125"): ("fill_and_correct", "fill_missing_only"),
    ("20200813_154808", "932122061900"): ("remove_discrepant",),
    ("20200813_154335", "932122062010"): ("fill_missing_only",),
}


def evaluate(work, cache, output, revision=REVISION, arm="reentry"):
    repo = BENCH.parents[2]
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", revision], text=True
    ).strip()
    sources = expected_sources(repo, revision, BENCH / "replay_dex_observations.py")
    runner = (BENCH / "replay_dex_observations.py").relative_to(repo)
    sources[runner.name] = hashlib.sha256(
        subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{revision}:{runner}"]
        )
    ).hexdigest()
    baseline = json.loads((HERE / "results.json").read_bytes())
    result = {}
    with (
        (output / f"{arm}-trajectories.tar.gz").open("wb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as saved,
    ):
        for folder, session, camera, target, model in CASES:
            name = f"{session}-{camera}-{target}"
            dest = work / name
            meta = json.loads((dest / "plan.json").read_bytes())
            shard = cache / folder / "data" / meta["subject"] / (session + ".tar")
            if sha(shard) != baseline["streams"][name]["source_sha256"]:
                raise ValueError("different original labels")
            points = cache / folder / "models" / model / "points.xyz"
            if sha(points) != baseline["streams"][name]["scoring_points_sha256"]:
                raise ValueError("different scoring mesh")
            mesh = np.loadtxt(points)
            truths = []
            with tarfile.open(shard) as tf:
                slot = yaml.safe_load(tf.extractfile("meta.yml"))["ycb_ids"].index(
                    target
                )
                for i in range(len(meta["frames"])):
                    with np.load(
                        io.BytesIO(
                            tf.extractfile(f"{camera}/labels_{i:06d}.npz").read()
                        ),
                        allow_pickle=False,
                    ) as labels:
                        mat = labels["pose_y"][slot]
                    truths.append(np.vstack([mat, [0, 0, 0, 1]]) if mat.any() else None)
            for tag in ("original", *STRESS.get((session, camera), ())):
                blob = (work / arm / name / f"{tag}.json.gz").read_bytes()
                new = json.loads(gzip.decompress(blob))
                oldfile = dest / f"{tag}.json.gz"
                expected = baseline["streams"][name]["scores"][tag]
                if sha(oldfile) != expected["trajectory_sha256"]:
                    raise ValueError(
                        "prior trajectory does not match the archived audit"
                    )
                old = json.loads(gzip.decompress(oldfile.read_bytes()))
                for k in (
                    "gpu",
                    "host_boot_sha256",
                    "backend",
                    "frames",
                    "target",
                    "decoded_inputs_sha256",
                    "archive_sha256",
                ):
                    if new[k] != old[k]:
                        raise ValueError(f"input or environment mismatch for {k}")
                if new["implementation"] != dict(
                    old["implementation"], python_sources=sources
                ):
                    raise ValueError("unexpected worker change")
                entry = tarfile.TarInfo(f"{name}/{tag}.json.gz")
                entry.size = len(blob)
                saved.addfile(entry, io.BytesIO(blob))
                methods = Counter(
                    (r.get("temporal") or {}).get("method")
                    for r in new.get("pose_checks", [])
                )
                result[f"{name}/{tag}"] = {
                    **full_score(new["poses"], truths, mesh),
                    "raw_sha256": hashlib.sha256(blob).hexdigest(),
                    "changed_pose_or_abstention_frames": [
                        i
                        for i, (a, b) in enumerate(
                            zip(new["poses"], old["poses"], strict=True)
                        )
                        if a != b
                    ],
                    "confirmed_reentries": methods[
                        "reacquisition_confirmed_by_target_reprojection"
                    ],
                }
    return {"revision": revision, "streams": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "cache", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--arm", default="reentry")
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2, allow_nan=False))
