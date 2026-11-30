from pathlib import Path
from io import BytesIO
import hashlib
import json
import subprocess
import tarfile
from zipfile import ZipFile

here = Path(__file__).resolve().parent
data = here.parent / "dex-sparse-origin"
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
with tarfile.open(here/"packet.tgz", "w:gz", compresslevel=2, dereference=True) as tar:
    frozen(tar, "a2ee3f3b41219c5090eb29b3583d9dfb5973da8c", ["evidencescene"])
    frozen(tar, "ae3443c1f7225d539f593ad84e9b5edb3594121b", [bench/"registered_replay_backend.py", bench/"cache_dex_s0.py",
                             bench/"replay_dex_observations.py", "benchmarks/competitors/2026-11-21-public-suite/suite_common.py"])
    tar.add(Path.home()/".cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth", "weights/raft_small_C_T_V2-01064c6d.pth")
    overlay=here.parent/'contact-landmarks/overlay'
    for path in sorted(overlay.iterdir()):
        if path.name!='__pycache__':
            tar.add(path, 'overlay/'+path.name, filter=lambda ti: None if '__pycache__' in ti.name.split('/') else ti)
    tar.add(here.parent/'contact-landmarks/hand_landmarker.task','weights/hand_landmarker.task')
    tar.add(here/'preflight.py','preflight.py')
    tar.add(here/"worker.py", "worker.py")
parts=[]
with (here/"packet.tgz").open("rb") as source:
    while block:=source.read(6*1024**2):
        name=f"es-dex-grasp-submap-part-{len(parts):03d}"
        (here/name).write_bytes(block)
        parts.append((name,hashlib.sha256(block).hexdigest()))
(here/"es-dex-grasp-submap-parts.json").write_text(json.dumps(parts))
