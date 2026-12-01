from pathlib import Path
import gzip,hashlib,io,json,shutil,subprocess,tarfile
import sys
import numpy as np
c=Path.home()/'.cache/evidencescene-colab';source=c/'cloud-cuda-sift-pairs';work=Path('/home/hugh/tc/evidencescene-v3.1')
dest=work/'benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/cuda-background-matches'
sys.path.insert(0,str(work/'benchmarks/replacements/dense-rgbd-odometry'))
from frozen_pose_workers import verify_raw, identity_digest
locks = {arm:json.loads((source/(arm+'-workers.json')).read_bytes()) for arm in ('control','candidate')}
dest.mkdir(exist_ok=True,parents=True)
scene='004_007_024_037_040_052'
runs=[];inputs={};pose_changes=[];gpu=None
for rnd in ('1','2'):
 for name in ('040_large_marker','004_sugar_box'):
    files=[source/'paired'/rnd/arm/scene/(name+'.json.gz') for arm in ('control','candidate')]
    if not all(p.exists() for p in files):raise ValueError(files)
    a,b=[json.loads(gzip.decompress(p.read_bytes())) for p in files]
    for k in ('decoded_inputs_sha256','host_boot_sha256','gpu','frames','first_visible','backend'):
        if a[k]!=b[k]:raise ValueError(k)
    for arm, data in [('control',a),('candidate',b)]:
        verify_raw(locks[arm], 'sdk-cuda', data)
    gpu=a['gpu']
    if inputs.setdefault(name,a['decoded_inputs_sha256'])!=b['decoded_inputs_sha256']:raise ValueError(name)
    changes=[i for i,(p,q) in enumerate(zip(a['poses'],b['poses'],strict=True)) if p!=q]
    pose_changes.append(dict(round=rnd,object=name,changed_pose_indices=changes))
    for arm,v,p in zip(('control','candidate'),(a,b),files):
        runs.append(dict(round=rnd,arm=arm,object=name,trajectory_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                         stream_elapsed_s=v['stream_elapsed_s'],stream_calls=len(v['update_ms']),
                         steady_p50_p95_ms=np.percentile(v['update_ms'][1:],[50,95]).tolist(),
                         gpu_usage=v['gpu_usage']))
with io.BytesIO() as stream:
 with tarfile.open(fileobj=stream,mode='w') as t:
    for p in sorted((source/'paired').glob('*/*/*/*.json.gz')):
        raw=p.read_bytes();m=tarfile.TarInfo(str(p.relative_to(source/'paired')));m.size=len(raw);t.addfile(m,io.BytesIO(raw))
 (dest/'paired-tracks.tar.gz').write_bytes(gzip.compress(stream.getvalue(),mtime=0))
s=dict(gpu=gpu,scene=scene,control_revision='2c7f977e56fe96595d56bb54a572d52ad0c4a21e',
       candidate_revision='14c83fd4f11b5de9239bc27bd8a82e753b466536',pose_changes=pose_changes,runs=runs,worker_locks_sha256={arm:identity_digest(lock) for arm,lock in locks.items()})
(dest/'stream-results.json').write_text(json.dumps(s,indent=2)+'\n')
for f in ('packet.py','launch.py','worker.py','progress.py','coordinator.py','archive.py','control-workers.json','candidate-workers.json'):shutil.copyfile(source/f,dest/f)
