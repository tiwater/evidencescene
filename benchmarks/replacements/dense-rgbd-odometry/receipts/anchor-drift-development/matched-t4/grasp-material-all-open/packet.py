from pathlib import Path
from io import BytesIO
import hashlib
import re
import json
import subprocess
import tarfile
from zipfile import ZipFile

here = Path(__file__).resolve().parent
data = here.parent / "dex-verified-transfer"
repo = Path("/home/hugh/tc/evidencescene-v3.1")
bench = Path("benchmarks/replacements/dense-rgbd-odometry")
def frozen(archive, commit, names):
    source = subprocess.check_output(["git", "-C", str(repo), "archive", commit, *map(str,names)])
    with tarfile.open(fileobj=BytesIO(source)) as tar:
        for member in tar:
            if member.isfile():
                stream = tar.extractfile(member)
                member.name = "sdk/" + member.name
                archive.addfile(member, stream)
with tarfile.open(here/"packet.tgz", "w:gz", compresslevel=1, dereference=True) as tar:
    frozen(tar, "9316da3864626e3bb85f15b0cf528bcb2bf1dc81", ["evidencescene"])
    frozen(tar, "ae3443c", [bench/"registered_replay_backend.py", bench/"cache_dex_s0.py",
                             bench/"replay_dex_observations.py", bench/"ycbm_validation.py", bench/"qualify.py", bench/"experimental_views.py", bench/"receipts/ycbm-scene-split.json", bench/"publication_comparison.py", "benchmarks/competitors/2026-11-21-public-suite/suite_common.py"])
    tar.add(here/"plan.json", "plan.json")
    tar.add(here/"worker.py", "worker.py")
parts=[]
with (here/"packet.tgz").open("rb") as source:
    while block:=source.read(6*1024**2):
        name=f"es-material-moving-part-{len(parts):03d}"
        (here/name).write_bytes(block)
        parts.append((name,hashlib.sha256(block).hexdigest()))
(here/"es-material-moving-parts.json").write_text(json.dumps(parts))
