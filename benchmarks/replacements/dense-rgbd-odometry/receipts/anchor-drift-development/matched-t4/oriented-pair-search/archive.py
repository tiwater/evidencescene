from pathlib import Path
from collections import defaultdict
import gzip,json,shutil,sys,tarfile,hashlib
root=Path(__file__).resolve().parent
bench=Path('/home/hugh/tc/evidencescene-v3.1/benchmarks/replacements/dense-rgbd-odometry')
sys.path.insert(0,str(bench))
from summarize_dex_search_trials import summarize,save
from frozen_pose_workers import verify_raw
receipts=bench/'receipts/anchor-drift-development'
old=receipts/'dex-development/matched-t4-grasp-silhouette-transfer'
rows={(r['session'],r['camera'],r['target']):r for r in json.loads((old/'rows.json').read_bytes())}
locks={a:json.loads((root/(a+'-workers.json')).read_bytes()) for a in ('control','candidate')}
recorded_native_bytes=(old/'implementations.json').read_bytes()
if hashlib.sha256(recorded_native_bytes).hexdigest()!='11e0ba823953efb61a9e2ea73297dab8fbf58bca1eae092d03cce24ea2e11284':raise ValueError('archived worker manifest changed')
native_lock=json.loads(recorded_native_bytes)
for lock in locks.values():
    old_worker=native_lock['workers']['bundletrack'];new_worker=lock['workers']['bundletrack']
    if any(new_worker[k]!=v for k,v in old_worker.items() if k!='python_sources'):raise ValueError('native runtime or binary mismatch')
    for name in ('pinned_bundletrack_runner.py','bundletrack_live_input.py','registered_replay_backend.py','replay_dex_observations.py'):
        if old_worker['python_sources'][name]!=new_worker['python_sources'][name]:raise ValueError(name)
streams=defaultdict(dict); refs={}
with tarfile.open(old/'paired-tracks.tar.gz') as tar:
    for f in (root/'paired').glob('*/*/*/*.json.gz'):
        rnd,arm,clip,name=f.relative_to(root/'paired').parts
        sub,rec,cam=clip.split('--');obj=int(name.split('.')[0]);key=f'{rec}-{cam}-{obj}'
        raw=f.read_bytes();verify_raw(locks[arm],'sdk-cuda',json.loads(gzip.decompress(raw)))
        streams[key][arm+'-'+rnd]=raw
        previous=tar.extractfile('results/control/'+clip+'/'+name).read()
        if hashlib.sha256(previous).hexdigest()!=rows[rec,cam,obj]['trajectory_sha256']['bundletrack']:raise ValueError(key)
        verify_raw(native_lock,'bundletrack',json.loads(gzip.decompress(previous)))
        refs[key]=previous
report,blobs=summarize(streams,refs)
out=receipts/'matched-t4/oriented-pair-search'
save(out,report,blobs)
for name in ('worker.py','packet.py','launch.py','progress.py','coordinator.py','archive.py','control-workers.json','candidate-workers.json'):
    shutil.copyfile(root/name,out/name)
