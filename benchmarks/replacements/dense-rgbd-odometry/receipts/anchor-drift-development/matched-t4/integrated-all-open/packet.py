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
    frozen(tar, "0bfaf9ecb42e2795dc2033ca35e914bd216ed39d", ["evidencescene"])
    frozen(tar, "d9b5f47", [bench/"registered_replay_backend.py", bench/"cache_dex_s0.py",
                             bench/"replay_dex_observations.py", bench/"ycbm_validation.py", bench/"qualify.py", bench/"experimental_views.py", bench/"receipts/ycbm-scene-split.json", bench/"publication_comparison.py", "benchmarks/competitors/2026-11-21-public-suite/suite_common.py"])
    tar.add(Path.home()/".cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth", "weights/raft_small_C_T_V2-01064c6d.pth")
    tar.add(here/"plan.json", "plan.json")
    for group, origin in json.loads((here/"plan.json").read_text()).items():
        if origin in ("spatial","prior"): continue
        directory = here.parent/(origin+"-transfer")/"data/inputs"/group
        for f in sorted(directory.iterdir()):
            if f.name=="_camera_settings.json":
                cam=json.loads(f.read_bytes())
                assert set(cam)=={"camera_settings"} and all(set(x)=={"intrinsic_settings"} and set(x["intrinsic_settings"])<={"fx","fy","cx","cy","s"} for x in cam["camera_settings"])
            elif f.name=="_object_settings.json":
                obj=json.loads(f.read_bytes())
                assert set(obj)=={"exported_objects"} and all(set(x)=={"class","segmentation_class_id"} for x in obj["exported_objects"])
            else: assert re.fullmatch(r"[0-9]{6}(?:[.]jpg|[.](?:depth|seg)[.]png)",f.name)
            tar.add(f, "inputs/"+group+"/"+f.name, recursive=False)
    tar.add(here/"worker.py", "worker.py")
parts=[]
with (here/"packet.tgz").open("rb") as source:
    while block:=source.read(6*1024**2):
        name=f"es-combined-moving-part-{len(parts):03d}"
        (here/name).write_bytes(block)
        parts.append((name,hashlib.sha256(block).hexdigest()))
(here/"es-combined-moving-parts.json").write_text(json.dumps(parts))
