"""Colab staging and isolated replay for the frozen publication worker."""

import fcntl
import json
import os
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

BASE = Path("/content")
ROOT = BASE / "es-publication-e88bf9c"
DRIVE = BASE / "drive/MyDrive"
CACHE = (
    DRIVE / "EvidenceScene/benchmark-observations" if DRIVE.is_dir() else ROOT / "cache"
)


def digest(path):
    with Path(path).open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
        return checksum.hexdigest()


def store(filename, expected, parts):
    folder = CACHE if filename != "worker.tgz" else ROOT
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if not path.is_file() or digest(path) != expected:
        if parts is None:
            return False
        with NamedTemporaryFile(dir=folder, delete=False) as out:
            staged = Path(out.name)
            for name in parts:
                with (BASE / name).open("rb") as part:
                    shutil.copyfileobj(part, out)
        if digest(staged) != expected:
            staged.unlink()
            raise ValueError("transferred packet checksum mismatch")
        staged.replace(path)
    if parts:
        for name in parts:
            (BASE / name).unlink(missing_ok=True)
    if filename == "worker.tgz":
        install = ROOT / expected
        if not install.is_dir():
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=ROOT) as tmp:
                staged = Path(tmp) / "bundle"
                with tarfile.open(path) as package:
                    package.extractall(staged, filter="data")
                staged.rename(install)
    return True


def replay(bundle, key, targets):
    pkg = ROOT / bundle
    sdk = pkg / "sdk"
    hand = BASE / "es-dex-grasp-submap"
    weights = (
        BASE / "es-dex-grasp-silhouette-transfer/weights/raft_small_C_T_V2-01064c6d.pth"
    )
    log = (hand / "preflight.log").read_text()
    if not any(
        "renderer:" in line and "NVIDIA" in line and "T4" in line
        for line in log.splitlines()
    ):
        raise RuntimeError("GPU hand landmark delegate needs to be provisioned")
    libs = sorted((BASE / "es31env/lib/python3.12/site-packages/nvidia").glob("*/lib"))
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUPY_GPU_MEMORY_LIMIT="536870912",
        EVIDENCESCENE_BOOTSTRAP_MODEL="/content/es-metric-transfer/model",
        EVIDENCESCENE_BUNDLESDF_SOURCE="/content/source",
        EVIDENCESCENE_BUNDLESDF_BUILD="/content/native",
        EVIDENCESCENE_BUNDLESDF_PREFIX="/content/prefix",
        EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS=str(weights),
        EVIDENCESCENE_GRASP_HAND_MODEL=str(hand / "weights/hand_landmarker.task"),
        ES_PUBLICATION_EGL_VENDOR=str(hand / "nvidia-egl.json"),
        ES_PUBLICATION_HAND_OVERLAY=str(hand / "overlay"),
        EVIDENCESCENE_LOFTR_CHECKPOINT="/content/weights/BundleTrack/LoFTR/weights/outdoor_ds.ckpt",
        PYTHONPATH=f"{sdk}:{sdk}/benchmarks/competitors/2026-11-21-public-suite:/content",
        LD_LIBRARY_PATH=":".join(
            map(
                str,
                [
                    "/content/native",
                    "/content/prefix/lib",
                    *libs,
                    "/usr/local/cuda/lib64",
                    "/usr/lib64-nvidia",
                ],
            )
        ),
    )
    results = ROOT / "results" / bundle
    results.mkdir(parents=True, exist_ok=True)
    with (ROOT / "dispatch.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        current = status(bundle, key)
        if current["live"]:
            if current["key"] != key or current["active_bundle"] != bundle:
                raise ValueError("different clip still running")
            return
        cmd = [
            "/content/es31env/bin/python",
            str(pkg / "publication_pair.py"),
            str(pkg / "observations.json.gz"),
            str(pkg / "workers.json"),
            str(CACHE),
            str(sdk),
            str(results),
            key,
            *map(str, targets),
        ]
        with (ROOT / "worker.log").open("a") as out:
            job = subprocess.Popen(
                cmd,
                env=env,
                cwd=pkg,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (ROOT / "pid.json").write_text(json.dumps([job.pid, key]))


def status(bundle, key):
    path = ROOT / "pid.json"
    pid, last = json.loads(path.read_bytes()) if path.is_file() else (0, None)
    proc = Path(f"/proc/{pid}")
    active_bundle = None
    try:
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        script = Path(os.fsdecode(argv[1])) if len(argv) > 1 else None
        if (
            script
            and script.name == "publication_pair.py"
            and script.parent.parent == ROOT
            and (proc / "stat").read_text().split()[2] != "Z"
        ):
            active_bundle = script.parent.name
    except (FileNotFoundError, ProcessLookupError):
        pass
    live = active_bundle is not None
    directory = ROOT / "results" / bundle
    tail = ""
    logfile = ROOT / "worker.log"
    if not live and logfile.is_file():
        with logfile.open("rb") as log:
            log.seek(max(0, logfile.stat().st_size - 500))
            tail = log.read().decode(errors="replace")
    return {
        "key": last,
        "active_bundle": active_bundle,
        "live": live,
        "available": sorted(f.name for f in directory.glob(key + "-*.tar")),
        "drive": CACHE != ROOT / "cache",
        "tail": tail,
    }
