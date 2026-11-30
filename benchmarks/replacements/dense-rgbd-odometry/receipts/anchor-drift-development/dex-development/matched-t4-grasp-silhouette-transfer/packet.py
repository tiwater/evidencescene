from pathlib import Path
from io import BytesIO
import hashlib
import json
import subprocess
import tarfile
from zipfile import ZipFile

here = Path(__file__).resolve().parent
data = here.parent / "dex-grasp-silhouette-transfer"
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
    frozen(tar, "34bd46a310f8fcdfc4e1a177b7ca62cf4c5ab6cf", ["evidencescene"])
    frozen(tar, "ae3443c", [bench/"registered_replay_backend.py", bench/"cache_dex_s0.py",
                             bench/"replay_dex_observations.py", "benchmarks/competitors/2026-11-21-public-suite/suite_common.py"])
    tar.add(Path.home()/".cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth", "weights/raft_small_C_T_V2-01064c6d.pth")
    tar.add(here/"worker.py", "worker.py")
    tar.add(data/"plan.json", "plan.json")
    plan = json.loads((data/"plan.json").read_text())
    assert len(plan)==8
    for clip in plan:
        path = data/"inputs"/clip["filename"]
        with ZipFile(path) as z:
            expected={"camera.json"}
            for i in range(clip["frames"]):
                expected.update((f"rgb/{i:06d}.jpg", f"seg/{i:06d}.png", f"depth/{i:06d}.png"))
            assert set(z.namelist())==expected
            assert set(json.loads(z.read("camera.json")))=={"frames","intrinsics","object_ids"}
        tar.add(path,"inputs/"+path.name)
parts=[]
with (here/"packet.tgz").open("rb") as source:
    while block:=source.read(6*1024**2):
        name=f"es-dex-grasp-silhouette-transfer-part-{len(parts):03d}"
        (here/name).write_bytes(block)
        parts.append((name,hashlib.sha256(block).hexdigest()))
(here/"es-dex-grasp-silhouette-transfer-parts.json").write_text(json.dumps(parts))
