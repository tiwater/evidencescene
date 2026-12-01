"""Compare both release SDKs on the sixty extra development tracks and all available pinned native tracks."""
import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np
from cache_dex_s0 import digest
from changed_dex_errors import scoring_data
from first_output_fallback import BASE, PC, aggregate, raw
from score_transfer import full_score
from transfer_origin_checks import roster

SDK='74e877a89acd4a8c0f0786b291bf281ee347a36c'
OUT=PC/'transfer-three-trackers'


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def wait_capacity():
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        host=next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
        if free>=4096 and host>=5767168:
            return
        time.sleep(8)


def collect(cache,repo,work):
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=SDK:
        raise ValueError('wrong expanded SDK revision')
    subprocess.run(['git','diff','--exit-code','HEAD','--','evidencescene','benchmarks/replacements/dense-rgbd-odometry'],cwd=repo,check=True)
    worker=cache/'reachable-source-sdk/evidencescene-reachable-sources/normal'
    bench=worker/'benchmarks/replacements/dense-rgbd-odometry'
    tool=bench/'replay_dex_observations.py'
    known=cache/'reachable-source-sdk/actual/trial/fresh'
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(worker),str(bench),str(cache/'contact-landmarks/overlay'))))
    # Use the same frozen worker identity and model checkpoints as the 202 original tracks.
    with tarfile.open(BASE/'dex-trajectories.tar.gz') as ar:
        expected=json.loads(gzip.decompress(ar.extractfile(ar.getnames()[0]).read()))['implementation']
    if digest(tool)!='60e5c08358e9b083f3f711e292b7e620f0167dcb718c4bc4ef79ab3c08f3019d':
        raise ValueError('unexpected release harness')
    expected['python_sources']['replay_dex_observations.py']=digest(tool)
    for path in (worker/'evidencescene/tracking').glob('*.py'):
        if digest(path)!=expected['python_sources'][path.name] or digest(path)!=digest(repo/'evidencescene/tracking'/path.name):
            raise ValueError('different release SDK content')
    with tarfile.open(BASE.parent/'reciprocal-fresh/reachable-sdk/trajectories.tar.gz') as ar:
        registered_members=ar.getnames()
    records=[]
    artifacts=[]
    for folder,r,target,name in roster(cache):
        packet=cache/folder/'inputs'/r['filename']
        path=work/name
        if not path.exists():
            wait_capacity()
            subprocess.run([sys.executable,str(tool),str(packet),'sdk-cuda',str(target),str(path)],
                           cwd=worker,env=env,check=True)
        row=read(path)
        if row['implementation']!=expected or row['archive_sha256']!=digest(packet) or row['target']!=target or row['frames']!=r['frames']:
            raise ValueError(f'wrong worker or observed stream {name}')
        sha=digest(path)
        if folder=='dex-reciprocal-foreground-transfer':
            # Existing archive includes both arms on two panels.
            member,=[m for m in registered_members if m.endswith('/'+name) and 'trial' in m.split('/') and 'fresh' in m.split('/')]
            with tarfile.open(BASE.parent/'reciprocal-fresh/reachable-sdk/trajectories.tar.gz') as ar:
                prior=raw(ar,member,digest(known/name))
                if prior['poses']!=row['poses'] or prior['decoded_inputs_sha256']!=row['decoded_inputs_sha256']:
                    raise ValueError('expanded-worker replay disagrees with previous trajectories')
        records.append(dict(stream=name,sha256=sha,decoded_inputs_sha256=row['decoded_inputs_sha256']))
        artifacts.append((path,name))
        print('verified expanded',len(records),name,flush=True)
    OUT.mkdir(exist_ok=True)
    with tarfile.open(OUT/'expanded-trajectories.tar.gz','w:gz') as ar:
        for path,name in artifacts:
            ar.add(path,arcname=name)
    (OUT/'manifest.json').write_text(json.dumps(dict(sdk=SDK,tracks=records),indent=2)+'\n')


def performance(runs):
    updates=np.concatenate([r['update_ms'][1:] for r in runs])
    times=[r.get('stream_elapsed_s') for r in runs]
    return dict(tracks=len(runs),postinitial_updates=len(updates),
                postinitial_update_ms_p50_p95=np.percentile(updates,[50,95]).tolist(),
                sampled_peak_gpu_mib=max(r['gpu_usage']['sampled_gpu_peak_mib'] for r in runs),
                process_peak_rss_kib=max(r['peak_rss_kib'] for r in runs),
                decoded_frames_per_stream_second=sum(r['frames'] for r in runs)/sum(times) if all(times) else None)


def score(cache, include_expanded):
    OUT.mkdir(exist_ok=True)
    origin=PC/'origin-check-transfer'
    meta={r['stream']:r for r in json.loads((origin/'scores.json').read_bytes())['tracks']}
    pure_index={r['stream']:r for r in json.loads((origin/'manifest.json').read_bytes())['tracks']}
    index={r['stream']:r for r in json.loads((OUT/'manifest.json').read_bytes())['tracks']} if include_expanded else {}
    native_root=cache/'ag-release-candidate/blind_fresh_4actions'
    prior=json.loads((native_root/'blind_fresh_vs_native_bt.json').read_bytes())['rows']
    prior_sdk_sha={f"{r['subject']}/{r['recording']}/{r['camera']}/{r['target']}.json.gz":r['ag_pure_sensor']['trajectory_sha256'] for r in prior}
    prior={f"{r['subject']}/{r['recording']}/{r['camera']}/{r['target']}.json.gz":r['native_bundletrack'] for r in prior}
    build=json.loads((BASE.parents[1]/'colab-t4/native-build.json').read_bytes())
    l4=json.loads((cache/'runners-pure-sensor/frozen-workers-l4.json').read_bytes())['workers']['bundletrack']['native']
    expected=dict(l4,build_binaries=build['published_build_sha256'])
    pure_lock=json.loads((cache/'runners-pure-sensor/frozen-workers-l4.json').read_bytes())['workers']['sdk-cuda']
    historic_harness='ec404fc6966ef0e56279896b392b333a3966c8726567022acd95f38d105f310d'
    groups={a:[] for a in ('pure','expanded','native','pure_with_gap_metadata')}
    paired={}
    records=[]
    meshes={}
    native_files=[]
    historical_sdk_files=[]
    with ExitStack() as stack:
        ex=stack.enter_context(tarfile.open(OUT/'expanded-trajectories.tar.gz')) if include_expanded else None
        older=stack.enter_context(tarfile.open(origin/'trajectories.tar.gz'))
        for folder,r,target,name in roster(cache):
            pure=raw(older,'isolated/'+name,pure_index[name]['isolated'])
            arms=dict(pure=pure)
            if include_expanded:
                arms['expanded']=raw(ex,name,index[name]['sha256'])
            truth,mesh=scoring_data(cache,folder,r['subject'],r['session'],r['camera'],target,r['frames'],meta[name],meshes)
            record=dict(stream=name,subject=r['subject'],session=r['session'],decoded_inputs_sha256=pure['decoded_inputs_sha256'],
                        pure_sha256=pure_index[name]['isolated'])
            if include_expanded:
                record['expanded_sha256']=index[name]['sha256']
            if folder=='verified-range-transfer':
                path=native_root/'native_bt_trajectories'/name
                native=read(path)
                if native['implementation']['native']!=expected or native['backend']!='bundletrack':
                    raise ValueError('incorrect published native build, checkpoint or configuration')
                sdk_path=native_root/'trajectories'/name
                historic=read(sdk_path)
                historical_sources={**pure_lock['python_sources'],'replay_dex_observations.py':historic_harness}
                if (historic['implementation']['python_sources']!=historical_sources or
                    native['implementation']['python_sources']['replay_dex_observations.py']!=historic_harness
                    or digest(sdk_path)!=prior_sdk_sha[name] or historic['poses']!=pure['poses']):
                    raise ValueError('historical SDK uses different code, runner or poses')
                arms['pure']=historic
                historical_sdk_files.append((sdk_path,name))
                record['isolated_replay_sha256']=record['pure_sha256']
                record['pure_sha256']=digest(sdk_path)
                groups['pure_with_gap_metadata'].append(pure)
                record['native_sha256']=digest(path)
                arms['native']=native
                native_files.append((path,name))
            for arm,run in arms.items():
                for key in ('archive_sha256','decoded_inputs_sha256','frames','target','gpu','host_boot_sha256'):
                    if run[key]!=pure[key]:
                        raise ValueError(f'different {key} for {name}')
                record[arm]=full_score(run['poses'],truth,mesh)
                if 'native' in arms:
                    groups[arm].append(run)
            if record['pure']!=meta[name]['primary']:
                raise ValueError('different pure-sensor scores')
            if 'native' in record:
                record['native_prior_auc_delta']=record['native']['auc']-prior[name]['auc']
                if any(record['native'][k]!=prior[name][k] for k in ('published','denominator','over90')) or abs(record['native_prior_auc_delta'])>1e-4:
                    raise ValueError('native independent score mismatch')
            records.append(record)
    if len(native_files)!=30 or len(prior)!=30 or len(records)!=60:
        raise ValueError('incomplete transfer comparison')
    with tarfile.open(OUT/'native-trajectories.tar.gz','w:gz') as ar:
        for path,name in native_files:
            ar.add(path,arcname=name)
    with tarfile.open(OUT/'matched-pure-trajectories.tar.gz','w:gz') as ar:
        for path,name in historical_sdk_files:
            ar.add(path,arcname=name)
    for subset,rr in [('all',records),('native_matched',[r for r in records if 'native' in r])]:
        for a,b in [('pure','expanded'),('native','pure'),('native','expanded')]:
            if any(a not in r or b not in r for r in rr):
                continue
            paired[f'{subset}_{b}_vs_{a}']=aggregate([(r['subject'],r['session'],r[a],r[b]) for r in rr])
    summary=dict(native_identity=expected,matched_sdk_tracking_sources=historical_sources,matched_sdk_revision='fb3fe81e5e62572b41716cea89d02edd8c1681fb',matched_pair_harness_sha256=historic_harness,gpu=groups['native'][0]['gpu'],boot_sha256=groups['native'][0]['host_boot_sha256'],
                 performance={k:performance(v) for k,v in groups.items() if v},summary=paired,tracks=records)
    filename='scores.json' if include_expanded else 'pure-native-scores.json'
    (OUT/filename).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('collect','score','pure-native'))
    for k in ('cache','repo','work'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.stage=='collect':
        collect(a.cache,a.repo,a.work)
    else:
        score(a.cache,a.stage=='score')
