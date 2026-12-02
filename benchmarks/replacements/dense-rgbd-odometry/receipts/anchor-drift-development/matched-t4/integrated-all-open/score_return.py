"""Verify paired GPU receipts and score returned development runs from original archives."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path(__file__).resolve().parent
cache = root.parent
repo = Path('/home/hugh/tc/evidencescene-v3.1')
bench = repo/'benchmarks/replacements/dense-rgbd-odometry'
sys.path.insert(0,str(bench))
from publication_comparison import publication_comparison
datasets = [cache/(name+'-transfer')/'data' for name in ('spatial','prior','rotation','link','metric')]
registered=json.loads((root/'plan.json').read_text())
comparisons=[]
native_build=None
frozen='0bfaf9ecb42e2795dc2033ca35e914bd216ed39d'
def sdk_source(name):
    if name in ('registered_replay_backend.py','replay_dex_observations.py'):
        return 'd9b5f47:'+str(bench.relative_to(repo)/name)
    if name=='bundletrack_live_input.py':return frozen+':evidencescene/primitives/'+name
    return frozen+':evidencescene/tracking/'+name
source_digests={}
archives = Path('/home/hugh/tc/ticos-edge/artifacts/public-benchmark-ycbm-20261029')
returned = root/'returned'
result = returned/'results'
boot_ids = set()
devices = set()
implementations = {}
report = {}
datasets = {p.name: data for data in datasets for p in (data/'inputs').iterdir()}
assert sorted(datasets)==sorted(registered) and len(registered)==10
scenes = sorted(datasets)
subset = sys.argv[1] if len(sys.argv) == 2 else None
if subset and subset not in scenes: raise ValueError(subset)
for scene in ([subset] if subset else scenes):
    inputs = datasets[scene]
    legacy = inputs.parent.name == 'spatial-transfer'
    dest = root/'scored'/scene
    tracks = []
    for arm in ('control', 'candidate'):
        (dest/arm).mkdir(exist_ok=True, parents=True)
        folder = result/arm/scene
        link = dest/arm/scene
        if not link.exists():
            link.symlink_to(folder)
    for marker in sorted((result/'pairs'/scene).glob('*.json')):
        pair = {}
        for arm, digest in json.loads(marker.read_text()).items():
            file = result/arm/scene/(marker.stem+'.json.gz')
            assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
            if arm=='control' and registered[scene] in ('spatial','prior'):
                native=cache/('cloud-metric-followup' if legacy else 'cloud-prior-transfer')/'returned/results/control'/scene/file.name
                assert hashlib.sha256(native.read_bytes()).hexdigest()==digest
            data = json.loads(gzip.decompress(file.read_bytes()))
            pair[arm] = data
            boot_ids.add(data['host_boot_sha256'])
            assert data['backend'] == {'control':'bundletrack','candidate':'sdk-cuda'}[arm]
            if data['first_visible'] is None:
                continue
            devices.add((data['gpu']['uuid'],data['gpu']['name'],data['gpu']['driver']))
            assert data['gpu_usage']['gpu_samples'] > 0
            assert len(data['update_ms']) == data['frames']-data['first_visible']
            identity=data['implementation']
            origin=registered[scene] if registered[scene] in ('spatial','prior') else 'fresh'
            assert implementations.setdefault((arm,origin if arm=='control' else 'all'),identity)==identity
            if arm=='candidate':
                for name,value in identity['python_sources'].items():
                    if name not in source_digests:
                        source_digests[name]=hashlib.sha256(subprocess.check_output(['git','-C',str(repo),'show',sdk_source(name)])).hexdigest()
                    assert source_digests[name]==value, name
            else:
                if native_build is None:native_build=identity['native']
                assert native_build==identity['native']
        assert pair['control']['decoded_inputs_sha256'] == pair['candidate']['decoded_inputs_sha256']
        assert pair['control'].get('gpu') == pair['candidate'].get('gpu')
        tracks.append(pair)
    assert len(tracks) == len(json.loads((inputs/'inputs'/scene/'_object_settings.json').read_text())['exported_objects'])
    subprocess.run([sys.executable,str(root/'ycbm_validation.py' if legacy else bench/'ycbm_validation.py'),'--development-group',scene,'score',str(inputs),str(archives),str(dest)],cwd=repo,env={**os.environ,'PYTHONPATH':str(bench)+':'+str(repo),'OPENBLAS_NUM_THREADS':'1'},check=True)
    rows = json.loads((dest/'paired-score.json').read_text())
    assert len(rows)==len(tracks)==21
    comparisons.extend((scene,scene,r['control'],r['candidate']) for r in rows if r['first_visible'] is not None)
    report[scene] = {}
    for arm in ('control', 'candidate'):
        stats = [r[arm] for r in rows if r['first_visible'] is not None]
        visible = [p[arm] for p in tracks if p[arm]['first_visible'] is not None]
        steady = [t for track in visible for t in track['update_ms'][1:]]
        n = sum(r['denominator'] for r in stats)
        report[scene][arm] = dict(
            visible=len(visible), labeled=n, published=sum(r['published'] for r in stats),
            over90=sum(r['over90'] for r in stats),
            failure_inclusive_frame_mean_auc=sum(r['denominator']*(r['auc'] or 0) for r in stats)/n,
            update_only_initial_ms=[t['update_ms'][0] for t in visible],
            update_only_steady_p50_p95_ms=np.percentile(steady,[50,95]).tolist(),
            max_worker_rss_kib=max(t['peak_rss_kib'] for t in visible),
            max_sampled_worker_gpu_mib=max(t['gpu_usage']['sampled_gpu_peak_mib'] for t in visible))
        if all('stream_elapsed_s' in t for t in visible):
            wall=sum(t['stream_elapsed_s'] for t in visible)
            report[scene][arm].update(decode_to_pose_fps=sum(len(t['update_ms']) for t in visible)/wall,
                scorable_postinitial_poses_per_wall_second=sum(r['published'] for r in stats)/wall)
assert len(boot_ids)==1 and None not in boot_ids and len(devices)==1
(root/'scored'/('summary-'+subset+'.json' if subset else 'summary.json')).write_text(json.dumps(dict(boot_id_sha256=next(iter(boot_ids)),gpu=next(iter(devices)),scenes=report, paired=publication_comparison(comparisons,[(s,s) for s in report]), registered_slots=21*len(report), sdk_revision=frozen, sdk_source_sha256=source_digests, native=native_build),indent=2)+'\n')
print(json.dumps(report))
