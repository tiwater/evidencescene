import gzip
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
publication = root.parent / "holdout-e88bf9c"
data = root.parent / "dex-planar-grasp-transfer"
repo = Path("/home/hugh/tc/evidencescene-v3.1")
bench = Path("benchmarks/replacements/dense-rgbd-odometry")
sys.path.insert(0, str(repo / bench))
from publication_pair import checksum

package = publication / "worker.tgz"
assert (
    checksum(package)
    == "f67726a3705983000c86ab7d0f21aed66b59f14a047186408ada6e7dad00b87c"
)
if not (root / "sdk" / bench / "replay_dex_observations.py").is_file():
    with tarfile.open(package) as archive:
        archive.extractall(root, filter="data")
lock = json.loads((root / "workers.json").read_bytes())["workers"]["sdk-cuda"]
plan = json.loads((data / "plan.json").read_bytes())
assert len(plan) == 8 and sum(len(c["objects"]) for c in plan) == 32
env = dict(
    os.environ,
    PYTHONPATH=str(root / "sdk") + ":" + str(root.parent / "contact-landmarks/overlay"),
)
for clip in plan:
    archive = data / "inputs" / clip["filename"]
    packet_sha = checksum(archive)
    assert archive.stem.endswith("-" + packet_sha)
    for target in clip["objects"]:
        dest = (
            root
            / "results"
            / clip["subject"]
            / clip["session"]
            / clip["camera"]
            / f"{target}.json.gz"
        )
        if not dest.is_file():
            subprocess.run(
                [
                    sys.executable,
                    str(root / "sdk" / bench / "replay_dex_observations.py"),
                    str(archive),
                    "sdk-cuda",
                    str(target),
                    str(dest),
                ],
                cwd=root / "sdk",
                env=env,
                check=True,
            )
        row = json.loads(gzip.decompress(dest.read_bytes()))
        if (
            row["frames"] != clip["frames"]
            or len(row["poses"]) != row["frames"]
            or row["archive_sha256"] != packet_sha
            or row["target"] != target
            or row["gpu"]["name"] != "NVIDIA GeForce RTX 5090"
            or row["backend"] != "sdk-cuda"
        ):
            raise ValueError(f"wrong local development receipt {dest}")
        for k in (
            "metric_depth_prior",
            "hand_landmarker_weights_sha256",
            "flow_weights_sha256",
            "python_sources",
        ):
            if lock[k] != row["implementation"][k]:
                raise ValueError(f"wrong {k} {dest}")
        print(clip["session"], clip["camera"], target, flush=True)
