"""Verify and summarize four repeated SDK processes for each opened development stream."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2]
REPO = BENCH.parents[2]
sys.path.insert(0, str(BENCH))
from audit_local_sdk_identity import expected_sources
from publication_comparison import stream_receipt

REVISIONS = {
    "control": "e88bf9c3c53f05f0616bd989955d21f869aa37ea",
    "candidate": "74d957fd4d67bed75e1f8c368cf2ecc6cefb0418",
}
SEQUENCES = [
    "20200813_154808-932122061900-17",
    "20200813_154808-836212060125-17",
    "20200709_145837-836212060125-11",
    "20200813_154335-932122062010-15",
    "004_007_024_037_040_052/040_large_marker",
    "004_007_024_037_040_052/004_sugar_box",
]
ORDER = ("control-1", "candidate-1", "candidate-2", "control-2")


def pose_digest(poses):
    digest = hashlib.sha256()
    for pose in poses:
        if pose is None:
            digest.update(b"0")
        else:
            matrix = np.asarray(pose, dtype="<f8")
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError("invalid pose")
            digest.update(b"1" + matrix.tobytes())
    return digest.hexdigest()


def summarize(archive, candidate=REVISIONS["candidate"], control=REVISIONS["control"]):
    revisions = {"control": control, "candidate": candidate}
    workers = {}
    identities = {}
    device = {}
    results = {}
    with TemporaryDirectory() as tmp:
        harness = Path(tmp) / "replay_dex_observations.py"
        for arm, revision in revisions.items():
            source = str(BENCH.relative_to(REPO) / harness.name)
            harness.write_bytes(
                subprocess.check_output(
                    ["git", "-C", str(REPO), "show", f"{revision}:{source}"]
                )
            )
            workers[arm] = expected_sources(REPO, revision, harness)
    expected_files = {f"{s}/{t}.json.gz" for s in SEQUENCES for t in ORDER}
    with tarfile.open(archive, "r:gz") as tf:
        if sorted(tf.getnames()) != sorted(expected_files):
            raise ValueError("incomplete trial archive")
        for sequence in SEQUENCES:
            trials = {}
            inputs = None
            poses = None
            for rep in ORDER:
                arm = rep.split("-")[0]
                blob = tf.extractfile(f"{sequence}/{rep}.json.gz").read()
                row = json.loads(gzip.decompress(blob))
                identity = row["implementation"]
                if (
                    row["backend"] != "sdk-cuda"
                    or identity["python_sources"] != workers[arm]
                ):
                    raise ValueError(f"source mismatch in {sequence} {rep}")
                if identity != identities.setdefault(arm, identity):
                    raise ValueError("mixed implementations within arm")
                hardware = {"gpu": row["gpu"], "boot": row["host_boot_sha256"]}
                if device and device != hardware:
                    raise ValueError("compared multiple physical GPUs or boots")
                device = hardware
                first = row.get("first_visible", 0)
                if "/" in sequence:
                    if sequence != f"{row['scene']}/{row['object']}":
                        raise ValueError("wrong YCB-M recording or object")
                elif str(row["target"]) != sequence.split("-")[-1]:
                    raise ValueError("wrong DexYCB object")
                ident = (
                    row["decoded_inputs_sha256"],
                    row.get("archive_sha256"),
                    row["frames"],
                    first,
                )
                if inputs is not None and inputs != ident:
                    raise ValueError("input or stream length differs")
                inputs = ident
                if (
                    first is None
                    or len(row["poses"]) != row["frames"]
                    or any(p is not None for p in row["poses"][:first])
                ):
                    raise ValueError("wrong observable interval")
                digest = pose_digest(row["poses"])
                if poses is not None and poses != digest:
                    raise ValueError(f"pose or abstention differs in {sequence} {rep}")
                poses = digest
                stream_receipt(row, row["frames"] - first)
                trials[rep] = {
                    "raw_sha256": hashlib.sha256(blob).hexdigest(),
                    "stream_seconds": row["stream_elapsed_s"],
                    "steady_p50_p95_ms": np.percentile(
                        row["update_ms"][1:], [50, 95]
                    ).tolist(),
                    "cold_to_first_output_s": row["cold_start_to_first_output_s"],
                    "peak_rss_kib": row["peak_rss_kib"],
                    "sampled_gpu_peak_mib": row["gpu_usage"]["sampled_gpu_peak_mib"],
                }
            results[sequence] = {
                "packet_sha256": inputs[1],
                "decoded_inputs_sha256": inputs[0],
                "frames": inputs[2],
                "first_measured_frame": inputs[3],
                "published": sum(p is not None for p in row["poses"]),
                "pose_float64_and_abstention_sha256": poses,
                "trials": trials,
            }
    sources = "python_sources"
    if {k: v for k, v in identities["control"].items() if k != sources} != {
        k: v for k, v in identities["candidate"].items() if k != sources
    }:
        raise ValueError(
            "libraries or model weights differ between the implementations"
        )
    return {"revisions": revisions, **device, "streams": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "raw-trials.tar.gz")
    parser.add_argument("--control", default=REVISIONS["control"])
    parser.add_argument("--candidate", default=REVISIONS["candidate"])
    args = parser.parse_args()
    print(json.dumps(summarize(**vars(args)), indent=2, allow_nan=False))
