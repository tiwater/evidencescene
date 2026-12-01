"""Verify a freshly provisioned GPU on one opened DexYCB stream before official dispatch."""

import argparse
import json
from pathlib import Path

from collect_colab import HERE, Runtime, package
from publication_pair import checksum


def check(cache, work, session, cli):
    lock = json.loads((HERE / "workers.json").read_bytes())
    bundle = package(work, lock)
    sha = checksum(bundle)
    if sha != "f67726a3705983000c86ab7d0f21aed66b59f14a047186408ada6e7dad00b87c":
        raise ValueError("different admission worker")
    vm = Runtime(cli, session)
    vm.stage(bundle, sha)
    development = cache / "dex-sparse-origin"
    row = json.loads((development / "plan.json").read_bytes())[0]
    filename = row["filename"]
    clip = {
        "dataset": "dex-s0",
        "subject": row["subject"],
        "session": row["session"],
        "camera": row["camera"],
        "sha256": checksum(development / "inputs" / filename),
        "frames": row["frames"],
        "targets": [row["objects"][0]],
        "file": filename,
    }
    key = "admission-" + sha
    vm.code += """
def admission(src, name, clip):
    import gzip
    source=ROOT/src
    dest=ROOT/name
    dest.mkdir(exist_ok=True)
    for member in ("workers.json","sdk","publication_pair.py","frozen_pose_workers.py"):
        link=dest/member
        if not link.exists():
            link.symlink_to(source/member)
    (dest/"observations.json.gz").write_bytes(gzip.compress(json.dumps({"clips":[clip]}).encode(),mtime=0))
"""
    vm.invoke("admission", sha, key, clip)
    dest = work / ("development-admission-" + session)
    dest.mkdir(exist_ok=True)
    vm.run(clip, key, development / "inputs", dest, lock)
    print("Matched GPU admission verified on opened development stream.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("session")
    p.add_argument("--cli", default="colab")
    args = p.parse_args()
    check(args.cache, args.work, args.session, args.cli)
