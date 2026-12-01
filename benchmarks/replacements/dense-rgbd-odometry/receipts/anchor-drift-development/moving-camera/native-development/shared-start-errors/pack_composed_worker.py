"""Build a deterministic source bundle for the measured initialization and flow SDK."""

import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from combined_dex_native import SDK, OUT
from live_initialization import ALTERNATE, BENCH


def sources(repo, sha, paths):
    archive = subprocess.check_output(
        ["git", "archive", "--format=tar", sha, "--", *paths], cwd=repo
    )
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as ar:
        for item in ar:
            if item.isfile():
                yield item.name, ar.extractfile(item).read()


def pack(repo, alternate, path, sdk=SDK):
    files = {}
    for name, root, sha, paths in (
        (
            "primary",
            repo,
            sdk,
            [
                "LICENSE",
                "evidencescene",
                *(
                    str(Path(BENCH) / f)
                    for f in (
                        "registered_replay_backend.py",
                        "ycbm_validation.py",
                        "replay_dex_observations.py",
                        "cache_dex_s0.py",
                        "receipts/ycbm-scene-split.json",
                    )
                ),
            ],
        ),
        ("alternate", alternate, ALTERNATE, ["LICENSE", "evidencescene/tracking"]),
    ):
        for key, value in sources(root, sha, paths):
            files[name + "/" + key] = value
    scripts = Path(__file__).resolve().parent
    for name in (
        "composed_entry.py",
        "combined_gap_worker.py",
        "combined_moving_worker.py",
    ):
        files[name] = (scripts / name).read_bytes()
    assets = {}
    with tarfile.open(OUT / "trajectories.tar.gz") as ar:
        for m in ar:
            if not m.name.startswith("combined/"):
                continue
            r = json.loads(gzip.decompress(ar.extractfile(m).read()))["composed_sdk"]
            if r["alternate_loaded"]:
                for key, value in r["alternate_sources"]["assets"].items():
                    name = (
                        "flow"
                        if key.endswith(".pth")
                        else "hand"
                        if key.endswith(".task")
                        else key
                    )
                    if name in assets and assets[name] != value:
                        raise ValueError("conflicting asset identities")
                    assets[name] = value
    if set(assets) != {
        "flow",
        "hand",
        "model.safetensors",
        "config.json",
        "preprocessor_config.json",
    }:
        raise ValueError("incomplete asset identities")
    lock = dict(
        sdk=sdk,
        alternate=ALTERNATE,
        assets=assets,
        files={k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())},
    )
    files["lock.json"] = (json.dumps(lock, sort_keys=True, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as ar,
    ):
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o644
            ar.addfile(item, io.BytesIO(data))
    with path.open("rb") as stream:
        print(
            hashlib.file_digest(stream, "sha256").hexdigest(),
            len(lock["files"]),
            flush=True,
        )


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))
