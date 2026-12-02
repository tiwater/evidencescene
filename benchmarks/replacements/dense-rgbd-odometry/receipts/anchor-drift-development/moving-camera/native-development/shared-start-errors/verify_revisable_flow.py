"""Replay every existing DexYCB development flow addition and verify its source transform."""

from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
from first_output_fallback import PC
from live_initialization import ALTERNATE, BENCH, digest
from test_descriptor_motion import enrollment

REV = "97448f52e35f3d5304b3bc8e5689d83c8138711f"
OUT = PC / "revisable-flow"


def verify(cache, repo, alternate):
    for path, commit in ((repo, REV), (alternate, ALTERNATE)):
        if (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=path
            ).strip()
            != commit
        ):
            raise ValueError("different checkout")
        subprocess.run(
            ["git", "diff", "--exit-code", "HEAD", "--", "evidencescene", "benchmarks"],
            cwd=path,
            check=True,
        )
    worker = Path(__file__).with_name("combined_gap_worker.py")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(repo), str(repo / BENCH), str(cache / "contact-landmarks/overlay"))
        ),
        OPENBLAS_NUM_THREADS="1",
    )
    work = cache / "revisable-flow" / REV
    files = []
    records = []
    for group in ("transfer", "grasped", "remaining"):
        decisions = PC / "flow-gap-depth/measured" / (group + "-decisions.json.gz")
        base = {
            r["stream"]: r
            for r in json.loads(gzip.decompress(decisions.read_bytes()))["tracks"]
        }
        with ExitStack() as stack:
            for name, folder, filename, d, _, _, source in enrollment(
                cache, group, stack
            ):
                row = base[name]
                adds = {
                    e["frame"]: e["pose"]
                    for e in row["events"]
                    if e["result"] == "supplement"
                }
                if not adds:
                    continue
                packet = cache / folder / "inputs" / filename
                if row["baseline"] != source or digest(packet) != row["archive_sha256"]:
                    raise ValueError("different source or observation stream")
                dst = work / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                        out = Path(tmp) / "result.json.gz"
                        with (Path(tmp) / "worker.log").open("w+") as log:
                            run = subprocess.run(
                                [
                                    sys.executable,
                                    worker,
                                    repo,
                                    alternate,
                                    packet,
                                    str(d["target"]),
                                    out,
                                ],
                                cwd=repo,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                            )
                            if run.returncode:
                                log.seek(0)
                                raise RuntimeError(log.read()[-2000:])
                        out.replace(dst)
                raw = json.loads(gzip.decompress(dst.read_bytes()))
                if any(
                    raw[k] != d[k]
                    for k in (
                        "frames",
                        "decoded_inputs_sha256",
                        "target",
                        "gpu",
                        "host_boot_sha256",
                    )
                ):
                    raise ValueError("different replay conditions")
                if raw["poses"] != [adds.get(i, p) for i, p in enumerate(d["poses"])]:
                    raise ValueError("published poses or omissions changed")
                if any(
                    raw["implementation"]["python_sources"].get(p.name) != digest(p)
                    for p in (repo / "evidencescene/tracking").glob("*.py")
                ):
                    raise ValueError("wrong tracking worker")
                proof = raw["composed_sdk"]["gaps"]
                if [e["frame"] for e in proof] != sorted(adds):
                    raise ValueError("missing source evidence")
                for e in proof:
                    origin = e["source_frame"]
                    if (
                        origin >= e["frame"]
                        or e["source_camera_from_object"] != d["poses"][origin]
                    ):
                        raise ValueError("incorrect measured source")
                    rebuilt = (
                        np.array(e["target_camera_from_source_camera"])
                        @ e["source_camera_from_object"]
                    )
                    np.testing.assert_array_equal(rebuilt, adds[e["frame"]])
                files.append((name, dst))
                records.append(
                    dict(
                        stream=name,
                        group=group,
                        frames=raw["frames"],
                        added=list(adds),
                        public_sha256=digest(decisions),
                        primary_sha256=source,
                        sha256=digest(dst),
                    )
                )
    if len(files) != 9 or sum(len(r["added"]) for r in records) != 16:
        raise ValueError("incomplete development recovery panel")
    OUT.mkdir(exist_ok=True)
    with tarfile.open(OUT / "trajectories.tar.gz", "w:gz") as ar:
        for name, path in files:
            ar.add(path, arcname=name)
    (OUT / "verification.json").write_text(
        json.dumps(
            dict(
                sdk=REV,
                alternate=ALTERNATE,
                worker_sha256=digest(worker),
                tracks=records,
            ),
            indent=2,
        )
        + "\n"
    )
    print("verified", len(records), sum(r["frames"] for r in records), flush=True)


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
