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
def frozen(archive, commit, names, prefix):
    source = subprocess.check_output(["git", "-C", str(repo), "archive", commit, *map(str,names)])
    with tarfile.open(fileobj=BytesIO(source)) as tar:
        for member in tar:
            if member.isfile():
                stream = tar.extractfile(member)
                member.name = prefix + "/" + member.name
                archive.addfile(member, stream)
with tarfile.open(here/"packet.tgz", "w:gz", compresslevel=1, dereference=True) as tar:
    for arm, rev in (('control', '3d89994371616782eb0225a93212c9ce3a306927'), ('candidate', 'e88bf9c3c53f05f0616bd989955d21f869aa37ea')):
        frozen(tar, rev, ['evidencescene'], arm)
        frozen(tar, "ae3443c", [bench/"registered_replay_backend.py", bench/"cache_dex_s0.py",
                             bench/"replay_dex_observations.py", bench/"ycbm_validation.py", bench/"qualify.py", bench/"experimental_views.py", bench/"receipts/ycbm-scene-split.json", bench/"publication_comparison.py", "benchmarks/competitors/2026-11-21-public-suite/suite_common.py"], arm)
    tar.add(here/"worker.py", "worker.py")
