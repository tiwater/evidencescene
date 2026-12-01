"""Check every parent and candidate development pose, including returned frame zero."""

import gzip
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[2] / "grasp-gap-motion"


def verify():
    files = [PARENT / "full-sdk-scores.json", HERE / "scores.json"]
    reports = [json.loads(f.read_bytes()) for f in files]

    def index(report):
        return {
            "{subject}/{recording}/{camera}/{target}.json.gz".format_map(r): r
            for r in report["rows"]
        }

    a, b = map(index, reports)
    if a.keys() != b.keys() or len(a) != 202:
        raise ValueError("incomplete DexYCB development roster")
    matrices = abstentions = positions = 0
    changed = []
    with (
        tarfile.open(PARENT / "full-sdk-trajectories.tar.gz") as old,
        tarfile.open(HERE / "trajectories.tar.gz") as new,
    ):
        if any(set(t.getnames()) != a.keys() for t in (old, new)):
            raise ValueError("unexpected archived trajectories")
        for name in sorted(a):
            pair = []
            for score, worker in ((a[name], old), (b[name], new)):
                packet = worker.extractfile(name).read()
                if hashlib.sha256(packet).hexdigest() != score["sha256"]:
                    raise ValueError("changed trajectory")
                pair.append(json.loads(gzip.decompress(packet)))
            before, after = pair
            if any(
                before[k] != after[k]
                for k in (
                    "decoded_inputs_sha256",
                    "archive_sha256",
                    "frames",
                    "target",
                    "gpu",
                    "host_boot_sha256",
                )
            ):
                raise ValueError("different replay inputs or hardware")
            for i, (p, q) in enumerate(
                zip(before["poses"], after["poses"], strict=True)
            ):
                positions += 1
                if p is None and q is None:
                    abstentions += 1
                elif (
                    p is not None
                    and q is not None
                    and np.array_equal(
                        np.asarray(p, dtype="<f8").view("<u8"),
                        np.asarray(q, dtype="<f8").view("<u8"),
                    )
                ):
                    matrices += 1
                else:
                    changed.append([name, i])
    return dict(
        parent=reports[0]["candidate"],
        candidate=reports[1]["candidate"],
        tracks=len(a),
        positions_including_initialization=positions,
        identical_matrices=matrices,
        identical_abstentions=abstentions,
        changed=changed,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
