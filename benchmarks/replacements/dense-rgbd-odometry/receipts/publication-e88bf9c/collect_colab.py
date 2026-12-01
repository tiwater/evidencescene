"""Upload observation packets and return each verified pair before scoring either dataset."""

import argparse
import fcntl
import gzip
import io
import json
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
REPO = BENCH.parents[2]
sys.path.insert(0, str(BENCH))
from publication_pair import checksum, verify_packet


@dataclass(frozen=True)
class RegisteredComparison:
    assets: Path
    worker_lock_sha256: str
    package_sha256: str

    def inputs(self):
        roster = gzip.decompress((self.assets / "observations.json.gz").read_bytes())
        if sha256(roster).hexdigest() != "6e9fca2b2e3f9a03b5b0097900fb823ae95ff2b019d596bec3aea7a57c32f60c":
            raise ValueError("changed preregistered roster")
        lock = (self.assets / "workers.json").read_bytes()
        if sha256(lock).hexdigest() != self.worker_lock_sha256:
            raise ValueError("changed preregistered implementation lock")
        return roster, json.loads(lock)

    def build(self, cache, lock):
        worker = package(cache, lock, assets=self.assets)
        if checksum(worker) != self.package_sha256:
            raise ValueError("changed cloud worker archive")
        return worker


COMPARISONS = {
    "e88bf9c": RegisteredComparison(HERE,
        "fadf055617b629661cf1a796a519ee0127bc54a21df0732210c98e09a1d3f234",
        "f67726a3705983000c86ab7d0f21aed66b59f14a047186408ada6e7dad00b87c"),
    "74e877a": RegisteredComparison(HERE.parent / "publication-74e877a",
        "201d5c59e4a9eb4cf7a821ce8581339e21d593ea85f7c636fa30a68b4881ba99",
        "aab43d872603d520a2d6f7c8d6beca4c75c18d6d0824e7b42ba910aad561b4e5"),
}


def package(cache, lock, *, assets=HERE):
    harness = [
        "registered_replay_backend.py",
        "cache_dex_s0.py",
        "replay_dex_observations.py",
        "ycbm_validation.py",
        "qualify.py",
        "experimental_views.py",
        "receipts/ycbm-scene-split.json",
        "publication_comparison.py",
    ]
    suite = "benchmarks/competitors/2026-11-21-public-suite/suite_common.py"
    dest = cache / "worker.tgz"
    with TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / dest.name
        with (
            staged.open("wb") as fd,
            gzip.GzipFile(fileobj=fd, mode="wb", filename="", mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w") as archive,
        ):
            for commit, files in [
                (lock["sdk_revision"], ["evidencescene"]),
                (
                    lock["harness_revision"],
                    [str(BENCH.relative_to(REPO) / f) for f in harness] + [suite],
                ),
            ]:
                data = subprocess.check_output(
                    ["git", "-C", str(REPO), "archive", commit, *files]
                )
                with tarfile.open(fileobj=io.BytesIO(data)) as tree:
                    for member in tree.getmembers():
                        if member.isfile():
                            contents = tree.extractfile(member)
                            member.name = "sdk/" + member.name
                            archive.addfile(member, contents)
            for file in (
                BENCH / "publication_pair.py",
                BENCH / "frozen_pose_workers.py",
                assets / "observations.json.gz",
                assets / "workers.json",
            ):
                content = file.read_bytes()
                member = tarfile.TarInfo(file.name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
        staged.replace(dest)
    return dest


class Runtime:
    def __init__(self, cli, session):
        self.cli = cli
        self.session = session
        self.code = (HERE / "colab_runtime.py").read_text()

    def call(self, *args, timeout=180):
        error = ""
        for trial in range(5):
            try:
                done = subprocess.run(
                    [self.cli, "--auth", "adc", args[0], "-s", self.session, *args[1:]],
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=timeout,
                )
                if done.returncode == 0 and (args[0] != "exec" or done.stdout.strip()):
                    return done.stdout
                error = (done.stderr + done.stdout)[-900:]
            except subprocess.TimeoutExpired:
                error = f"timeout after {timeout}s"
            time.sleep(min(15, 2**trial))
        raise RuntimeError(error)

    def invoke(self, func, *args):
        with TemporaryDirectory() as tmp:
            script = Path(tmp) / "rpc.py"
            script.write_text(
                self.code
                + f"""
try:
    value = {func}(*{args!r})
except Exception:
    import traceback
    print(json.dumps({{"error": traceback.format_exc()[-2800:]}}))
else:
    print(json.dumps({{"result": value}}))
"""
            )
            reply = json.loads(
                self.call("exec", "-f", str(script)).strip().splitlines()[-1]
            )
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply["result"]

    def stage(self, path, sha):
        if self.invoke("store", path.name, sha, None):
            return
        if checksum(path) != sha:
            raise ValueError(f"local packet changed {path.name}")
        with TemporaryDirectory() as tmp, path.open("rb") as src:
            chunks = []
            while chunk := src.read(6 * 1024**2):
                part = Path(tmp) / f"es31-{sha}-{len(chunks):04d}.part"
                part.write_bytes(chunk)
                chunks.append(part)
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(
                    pool.map(
                        lambda f: self.call("upload", str(f), "/content/" + f.name),
                        chunks,
                    )
                )
            self.invoke("store", path.name, sha, [f.name for f in chunks])

    def run(self, clip, bundle, inputs, dest, lock):
        key = clip["sha256"]
        targets = {f"{key}-{obj}.tar": obj for obj in clip["targets"]}
        pending = set(targets)
        for name in tuple(pending):
            if (dest / name).is_file():
                verify_packet(dest / name, clip, targets[name], lock)
                pending.remove(name)
        if not pending:
            return
        self.stage(inputs / clip["file"], key)
        self.invoke(
            "replay",
            bundle,
            key,
            [obj for name, obj in targets.items() if name in pending],
        )
        while pending:
            state = self.invoke("status", bundle, key)
            for name in sorted(pending.intersection(state["available"])):
                with TemporaryDirectory(dir=dest) as tmp:
                    local = Path(tmp) / name
                    self.call(
                        "download",
                        f"/content/es-publication-e88bf9c/results/{bundle}/{name}",
                        str(local),
                    )
                    verify_packet(local, clip, targets[name], lock)
                    local.replace(dest / name)
                pending.remove(name)
                print(
                    f"{clip['session']} {targets[name]} verified; {len(pending)} remain in clip",
                    flush=True,
                )
            if pending:
                if not state["live"]:
                    raise RuntimeError(
                        f"worker exited before complete pair: {key} {state['tail']}"
                    )
                time.sleep(8)


def full_audit(clips, lock, dest):
    expected = {
        f"{clip['sha256']}-{obj}.tar" for clip in clips for obj in clip["targets"]
    }
    if len(expected) != 5317 or expected != {f.name for f in dest.glob("*.tar")}:
        raise ValueError(
            "complete independent evaluation requires exactly 5,317 verified pairs"
        )
    audited = {}
    for clip in clips:
        for obj in clip["targets"]:
            name = f"{clip['sha256']}-{obj}.tar"
            audited[name] = verify_packet(dest / name, clip, obj, lock)
    return audited


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "dex_observations", "ycb_packets"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--cli", default="colab")
    parser.add_argument("--session", default="es31-metric-transfer-t4")
    parser.add_argument(
        "--dex-first", action="store_true", help="start a second T4 on DexYCB"
    )
    parser.add_argument("--pack-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--candidate", choices=COMPARISONS, default="e88bf9c")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    comparison = COMPARISONS[args.candidate]
    roster, lock = comparison.inputs()
    clips = json.loads(roster)["clips"]
    dest = args.cache / "pairs"
    dest.mkdir(exist_ok=True)
    if not args.verify_only:
        worker = comparison.build(args.cache, lock)
        bundle = comparison.package_sha256
        print("worker sha256", bundle, flush=True)
        if args.pack_only:
            sys.exit(0)
        vm = Runtime(args.cli, args.session)
        vm.stage(worker, bundle)
        state = vm.invoke("status", bundle, "")
        if state["live"] and state["active_bundle"] != bundle:
            raise RuntimeError("another worker is using this GPU")
        queue = sorted(
            clips,
            key=lambda clip: (
                clip["sha256"] != state["key"],
                (clip["dataset"] == "dex-s0") != args.dex_first,
            ),
        )
        locks = args.cache / "clip-locks"
        locks.mkdir(exist_ok=True)
        while queue:
            busy = []
            for clip in queue:
                with (locks / clip["sha256"]).open("a") as claim:
                    try:
                        flags = fcntl.LOCK_EX
                        if not (state["live"] and state["key"] == clip["sha256"]):
                            flags |= fcntl.LOCK_NB
                        fcntl.flock(claim, flags)
                    except BlockingIOError:
                        busy.append(clip)
                        continue
                    inputs = (
                        args.dex_observations
                        if clip["dataset"] == "dex-s0"
                        else args.ycb_packets
                    )
                    vm.run(clip, bundle, inputs, dest, lock)
            queue = busy
            if busy:
                time.sleep(12)
    full_audit(clips, lock, dest)
    print("Complete paired roster verified and ready for offline scoring.", flush=True)
