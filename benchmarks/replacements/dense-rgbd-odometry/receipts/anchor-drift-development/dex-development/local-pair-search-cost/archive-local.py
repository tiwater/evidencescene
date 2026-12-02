import gzip,json,hashlib,sys,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
repo=Path('/home/hugh/tc/evidencescene-v3.1')
bench=repo/'benchmarks/replacements/dense-rgbd-odometry';out=bench/'receipts/anchor-drift-development/dex-development/local-pair-search-cost'
sys.path.insert(0,str(bench))
from summarize_dex_search_trials import summarize,save
from audit_local_sdk_identity import expected_sources
source={n:expected_sources(repo,rev,root/'replay_dex_observations.py') for n,rev in [('control','3d89994'),('candidate','e88bf9c')]}
trials={}
for d in (root/'streams').iterdir():
    trials[d.name]={}
    for f in d.glob('*.json.gz'):
        raw=f.read_bytes();arm=f.name.split('-')[0]
        if json.loads(gzip.decompress(raw))['implementation']['python_sources']!=source[arm]:raise ValueError(f)
        trials[d.name][f.name.split('.')[0]]=raw
data,blobs=summarize(trials);save(out,data,blobs)
for name in ['archive-local.py','benchmark.py','replay_dex_observations.py','sensor-benchmark.json','run-streams.sh']:shutil.copyfile(root/name,out/name)
profile=root.parent/'visible-surface-cost'
shutil.copyfile(profile/'measure_updates.py',out/'measure_updates.py')
for f in profile.glob('*/profile.json'):
    (out/(f.parent.name+'-profile.json')).write_bytes(f.read_bytes())
