from pathlib import Path
import json,hashlib,gzip,shutil
root=Path(__file__).resolve().parent
dst=Path('/home/hugh/tc/evidencescene-v3.1/benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/sdk-e88bf9c-28')
records=json.loads((root/'suite/independent-audit.json').read_bytes())
if len(records)!=28:raise ValueError('incomplete audit')
for p in (root/'suite').rglob('*'):
    if not p.is_file() or p.name not in ('poses.json.gz','score.json','independent-audit.json'):continue
    target=dst/p.relative_to(root/'suite')
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
for p in ('run.sh','archive.py'):shutil.copyfile(root/p,dst/p)
if len(list(dst.rglob('poses.json.gz')))!=28:raise ValueError('missing archived poses')
