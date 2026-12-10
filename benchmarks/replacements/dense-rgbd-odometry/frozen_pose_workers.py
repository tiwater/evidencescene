"""Bind benchmark worker receipts to an explicit tracker, harness, weights and GPU environment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
ARMS = ("sdk-cuda", "bundletrack")


def identity_digest(value):
    # Matches the digest in the original DexYCB per-track score receipts.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def freeze(repo, sdk_revision, harness_revision, measured, *, pure_sensor=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *map(str, args)])

    def file_hash(commit, path):
        return hashlib.sha256(git("show", f"{commit}:{path}")).hexdigest()

    sdk = git("rev-parse", "--verify", sdk_revision + "^{commit}").decode().strip()
    harness = git("rev-parse", "--verify", harness_revision + "^{commit}").decode().strip()
    # Older registered revisions predate the move of the tracker into benchmarks.
    folder = "benchmarks/tracking"
    if not git("ls-tree", sdk, folder):
        folder = "evidencescene/tracking"
    names = git("ls-tree", "--name-only", sdk + ":" + folder).decode().splitlines()
    sources = {n: file_hash(sdk, f"{folder}/{n}") for n in names if n.endswith(".py")}
    sources["bundletrack_live_input.py"] = file_hash(sdk, "evidencescene/primitives/bundletrack_live_input.py")
    for n in ("registered_replay_backend.py", "replay_dex_observations.py"):
        sources[n] = file_hash(harness, BENCH / n)
    weight_keys = ("metric_depth_prior", "flow_weights_sha256", "hand_landmarker_weights_sha256")
    workers = {}
    for arm in ARMS:
        worker = measured["workers"][arm]
        if worker["backend"] != arm or not worker["libraries"]:
            raise ValueError(f"missing measured {arm} environment")
        if arm == "bundletrack" and not worker["native"]["build_binaries"]:
            raise ValueError("missing native binary hashes")
        if arm == "sdk-cuda":
            if pure_sensor:
                if any(worker.get(k) for k in weight_keys):
                    raise ValueError("unexpected external neural weights in pure-sensor worker")
            elif not all(worker.get(k) for k in weight_keys):
                raise ValueError("missing GPU tracker model hashes")
        workers[arm] = dict(worker, python_sources=sources)
    device = measured["gpu"]
    return dict(
        sdk_revision=sdk,
        harness_revision=harness,
        gpu={k: device[k] for k in ("name", "driver")},
        workers=workers,
    )


def verify_device(lock, device):
    if any((device or {}).get(k) != lock["gpu"][k] for k in ("name", "driver")):
        raise ValueError("GPU model or driver differs from the frozen comparison")


def verify_raw(lock, backend, trajectory):
    if trajectory.get("backend") != backend or trajectory.get("implementation") != lock["workers"][backend]:
        raise ValueError(f"{backend} worker identity differs from the frozen comparison")
    verify_device(lock, trajectory.get("gpu"))


def verify_row(lock, row):
    expected = {arm: identity_digest(lock["workers"][arm]) for arm in ARMS}
    if row.get("implementation_sha256") != expected:
        raise ValueError("worker source, configuration, library, binary or weights differ from the frozen comparison")
    verify_device(lock, row.get("gpu"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sdk_revision")
    cli.add_argument("harness_revision")
    cli.add_argument("measured_environment", type=Path, help="verified implementations.json from the intended GPU environment")
    cli.add_argument("output", type=Path)
    cli.add_argument("--pure-sensor", action="store_true", help="bind a zero-checkpoint pure-sensor GPU worker")
    args = cli.parse_args()
    root = Path(__file__).resolve().parents[3]
    lock = freeze(
        root,
        args.sdk_revision,
        args.harness_revision,
        json.loads(args.measured_environment.read_text()),
        pure_sensor=args.pure_sensor,
    )
    args.output.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
