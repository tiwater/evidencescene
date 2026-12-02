"""Compare archived local GPU poses with the pinned native reference on identical inputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from publication_comparison import publication_comparison


def track(archive, name, digest):
    raw = archive.extractfile(name).read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"trajectory digest mismatch for {name}")
    return json.loads(gzip.decompress(raw))


def compare(sdk, native):
    def key(row):
        return tuple(row[k] for k in ("subject", "session", "camera", "target"))

    rows = json.loads((sdk / "summary.json").read_text())["rows"]
    reference = json.loads((native / "rows.json").read_text())
    indexed = {key(row): row for row in reference}
    if len(indexed) != len(reference) or len(rows) != len(reference):
        raise ValueError("local and native rosters differ")

    groups = {"all": [], "grasped": []}
    recordings = {name: set() for name in groups}
    devices = {}
    with tarfile.open(sdk / "candidate-tracks.tar.gz") as local, tarfile.open(native / "paired-tracks.tar.gz") as remote:
        for row in rows:
            subject, session, camera, obj = key(row)
            ref = indexed.pop(key(row))
            a = track(local, f"{subject}/{session}/{camera}/{obj}.json.gz", row["candidate"]["trajectory_sha256"])
            b = track(remote, f"results/control/{subject}--{session}--{camera}/{obj}.json.gz",
                      ref["trajectory_sha256"]["bundletrack"])
            for field in ("decoded_inputs_sha256", "archive_sha256", "target", "frames"):
                if a[field] != b[field]:
                    raise ValueError(f"{field} differs on {key(row)}")
            for arm, run in (("sdk", a), ("native", b)):
                if devices.setdefault(arm, run["gpu"]) != run["gpu"]:
                    raise ValueError(f"{arm} GPU changed")
            if a["backend"] != "sdk-cuda" or b["backend"] != "bundletrack" or row["grasped"] != ref["grasp_target"]:
                raise ValueError(f"arm or subgroup mismatch on {key(row)}")
            for group in (("all", "grasped") if row["grasped"] else ("all",)):
                recordings[group].add((subject, session))
                if ref["status"] == "scored":
                    groups[group].append((subject, session, ref["bundletrack"], row["candidate"]))
                elif row["candidate"]["denominator"]:
                    raise ValueError(f"unmatched scorable reference on {key(row)}")
    return dict(registered=len(rows), sdk_revision=json.loads((sdk / "revisions.json").read_text())["candidate"],
                native_receipt=native.name, gpus=devices,
                **{k: publication_comparison(groups[k], recordings[k]) for k in groups})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.sdk, args.native), indent=2, allow_nan=False))
