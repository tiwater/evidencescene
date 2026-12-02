from pathlib import Path
from io import BytesIO
import hashlib
import json
import subprocess
import tarfile
from zipfile import ZipFile

here = Path(__file__).resolve().parent
data = here.parent / "dex-compact-patch-transfer"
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
with tarfile.open(here/"packet.tgz", "w:gz", compresslevel=2) as tar:
    frozen(tar, "b8f3faf8f0e61def405794b289c00a06af8e57f9", ["evidencescene"])
    frozen(tar, "ae3443c", [bench/"registered_replay_backend.py", bench/"cache_dex_s0.py",
                             bench/"replay_dex_observations.py", "benchmarks/competitors/2026-11-21-public-suite/suite_common.py"])
    tar.add(here/"worker.py", "worker.py")
parts=[]
with (here/"packet.tgz").open("rb") as source:
    while block:=source.read(6*1024**2):
        name=f"es-dex-compact-patch-transfer-part-{len(parts):03d}"
        (here/name).write_bytes(block)
        parts.append((name,hashlib.sha256(block).hexdigest()))
(here/"es-dex-compact-patch-transfer-parts.json").write_text(json.dumps(parts))
