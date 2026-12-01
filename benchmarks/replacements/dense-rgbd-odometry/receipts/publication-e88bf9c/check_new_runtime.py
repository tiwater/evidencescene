"""Verify a freshly provisioned GPU on one opened DexYCB stream before official dispatch."""

import argparse
import json
from pathlib import Path

from collect_colab import COMPARISONS, Runtime
from publication_pair import checksum, verify_packet


def prior_admission(folder, boot, clip, lock):
    target = clip["targets"][0]
    filename = f"{clip['sha256']}-{target}.tar"
    # The first admitted T4 stored its receipt before per-boot folders were introduced.
    for path in (folder / boot / filename, folder / filename):
        if path.exists() and verify_packet(path, clip, target, lock)["boot"] == boot:
            return path
    return None


def check(cache, work, session, cli, install_models=False, candidate="e88bf9c"):
    comparison = COMPARISONS[candidate]
    _, lock = comparison.inputs()
    bundle = comparison.build(work, lock)
    sha = comparison.package_sha256
    vm = Runtime(cli, session)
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
    boot = vm.invoke("digest", "/proc/sys/kernel/random/boot_id")
    folder = work / ("development-admission-" + session)
    if prior_admission(folder, boot, clip, lock):
        print("Existing development pair verified on the current VM boot.", flush=True)
        return
    key = "admission-" + sha + "-" + boot
    state = vm.invoke("status", sha, "")
    if state["live"] and state["active_bundle"] != key:
        raise RuntimeError("GPU busy during admission; check the existing worker")
    if install_models and not state["live"]:
        from provision_models import provision

        provision(cache, work, vm)
    vm.stage(bundle, sha)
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
    dest = folder / boot
    dest.mkdir(parents=True, exist_ok=True)
    vm.run(clip, key, development / "inputs", dest, lock)
    target = clip["targets"][0]
    receipt = verify_packet(dest / f"{clip['sha256']}-{target}.tar", clip, target, lock)
    if receipt["boot"] != boot:
        raise ValueError("development admission came from a different VM boot")
    print("Matched GPU admission verified on opened development stream.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("session")
    p.add_argument("--cli", default="colab")
    p.add_argument(
        "--provision",
        action="store_true",
        help="install models when admitting a fresh VM",
    )
    p.add_argument("--candidate", choices=COMPARISONS, default="e88bf9c")
    args = p.parse_args()
    check(args.cache, args.work, args.session, args.cli, args.provision, args.candidate)
