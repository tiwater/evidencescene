"""Verify pose and abstention identity against all six frozen SDK development archives."""

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
from transfer_reentry import COHORTS

HERE = Path(__file__).resolve().parent


def read(archive, name, digest):
    blob = archive.extractfile(name).read()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("invalid archived trajectory")
    return json.loads(gzip.decompress(blob))


def audit(candidate, scores):
    rows = json.loads(scores.read_bytes())["rows"]
    hashes = {
        "{subject}/{recording}/{camera}/{target}.json.gz".format_map(r): r["sha256"]
        for r in rows
    }
    count = positions = published = 0
    changed = {}
    with tarfile.open(candidate) as current:
        if (
            len(rows) != 202
            or set(current.getnames()) != hashes.keys()
            or len(current.getnames()) != 202
        ):
            raise ValueError("invalid development roster")
        for suffix in COHORTS:
            folder = (
                HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
            )
            with tarfile.open(folder / "candidate-tracks.tar.gz") as prior:
                for r in json.loads((folder / "summary.json").read_bytes())["rows"]:
                    name = "{subject}/{session}/{camera}/{target}.json.gz".format_map(r)
                    a = read(prior, name, r["candidate"]["trajectory_sha256"])
                    b = read(current, name, hashes.pop(name))
                    for k in (
                        "archive_sha256",
                        "decoded_inputs_sha256",
                        "gpu",
                        "host_boot_sha256",
                        "frames",
                        "target",
                    ):
                        if a[k] != b[k]:
                            raise ValueError(f"unpaired {k}")
                    if a["frames"] != len(a["poses"]):
                        raise ValueError("truncated input")
                    for i, (u, v) in enumerate(
                        zip(a["poses"], b["poses"], strict=True)
                    ):
                        positions += 1
                        published += v is not None
                        if u is None and v is None:
                            continue
                        if (
                            u is None
                            or v is None
                            or np.asarray(u, dtype="<f8").tobytes()
                            != np.asarray(v, dtype="<f8").tobytes()
                        ):
                            changed.setdefault(name, []).append(i)
                    count += 1
    if hashes:
        raise ValueError("unmatched candidate rows")
    return {
        "tracks": count,
        "frame_positions_including_initialization": positions,
        "candidate_returned_matrices": published,
        "changed_frames": changed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("scores", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
