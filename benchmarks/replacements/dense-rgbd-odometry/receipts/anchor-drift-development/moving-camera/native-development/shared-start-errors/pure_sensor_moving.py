"""Verify a pure-sensor replay on the 17 open moving-camera scenes and score the two branches."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

from changed_dex_errors import DEV
from cache_dex_s0 import digest
from publication_comparison import publication_comparison
from pure_sensor_remaining import available
from score_ycbm_common_start import compare_track, read_meshes, read_references
from ycbm_validation import observation_identities

BENCH = Path('benchmarks/replacements/dense-rgbd-odometry')
DEV_SOURCES = ('spatial-transfer','metric-transfer','rotation-transfer','link-transfer','prior-transfer','foreground-flow-seven')


def score_panel(cache, repo, work, models, size, run):
    dev = DEV/'reachable-development'
    worker = cache/'runners-pure-sensor/frozen-workers-l4.json'
    if digest(worker) != '8160e7ac7c72483250a91e6616cf6505881188339aa4a8c855c5dd0bcf9ca809':
        raise ValueError('unexpected L4 registration')
    lock = json.loads(worker.read_bytes())['workers']['sdk-cuda']
    runner = repo/BENCH/'ycbm_validation.py'
    revision = 'fb3fe81e5e62572b41716cea89d02edd8c1681fb'
    runner_sha = digest(runner)
    if runner_sha != hashlib.sha256(subprocess.check_output(['git','-C',str(repo),'show',revision+':'+str(BENCH/'ycbm_validation.py')])).hexdigest():
        raise ValueError('changed YCB-M replay harness')
    split = json.loads((repo/BENCH/'receipts/ycbm-scene-split.json').read_bytes())
    ten = {p.parent.name for p in (dev/'ten').glob('*/scores.json')}
    opened = set(split['partitions']['development'])
    if len(ten)!=10 or len(opened)!=17 or not ten <= opened:
        raise ValueError('different development cohort')
    scenes = ten if size==10 else opened
    groups = defaultdict(list)
    for path in sorted((dev/'ten').glob('*/scores.json'))+[dev/'seven/scores.json']:
        for r in json.loads(path.read_bytes()):
            if r['scene'] in scenes:
                groups[r['scene']].append((path.parent,r))
    if set(groups)!=scenes or any(len(items)!=21 for items in groups.values()):
        raise ValueError('incomplete development roster')
    if not run:
        mesh_names={r['object'] for items in groups.values() for _,r in items if r.get('model_sha256')}
        meshes=read_meshes(models,mesh_names)
        native_reference={(r['scene'],r['object']):r for r in json.loads((dev/'ycbm-native-ten.json').read_bytes())['tracks']}
    records=[]
    archived=[]
    for scene, items in groups.items():
        found=[cache/d/'data' for d in DEV_SOURCES if (cache/d/'data/inputs'/scene).is_dir()]
        if len(found)!=1:
            raise ValueError('ambiguous or absent development input')
        data=found[0]
        n=split['frame_counts'][scene]
        if not run:
            observations=observation_identities(data/'inputs'/scene,n)
            truth=read_references(data/'truth'/scene,n)
        for loc,r in items:
            obj=r['object']
            first=r['first_visible']
            name=f'{scene}/{obj}.json.gz'
            path=work/name
            if run:
                if first is None:
                    continue
                if not path.exists():
                    while not available():
                        time.sleep(5)
                    env={k:v for k,v in os.environ.items() if not k.startswith('EVIDENCESCENE_')}
                    env['PYTHONPATH']=str(repo)
                    group=re.sub(r'_[a-z]+$','',scene)
                    subprocess.run([sys.executable,str(runner),'--development-group',group,'run',str(data/'inputs'),str(work),
                                    '--scene',scene,'--target',obj,'--backend','sdk-cuda','--measure-resources'],
                                   env=env,cwd=repo,check=True)
                raw=json.loads(gzip.decompress(path.read_bytes()))
                if (raw['implementation']['python_sources']!=lock['python_sources'] or
                    set(raw['implementation'])!=set(lock) or raw['first_visible']!=first or raw['frames']!=n):
                    raise ValueError('wrong measured worker/stream')
                print('verified',name,flush=True)
                continue
            start, observed=observations[obj]
            if start!=first:
                raise ValueError('different first mask')
            record=dict(scene=scene,object=obj,first_visible=first,decoded_inputs_sha256=observed)
            records.append(record)
            if first is None:
                record['status']='never_visible'
                continue
            with tarfile.open(loc/'trajectories.tar.gz') as sdk:
                blob=sdk.extractfile('candidate/'+name).read()
            if hashlib.sha256(blob).hexdigest()!=r['candidate_sha256']:
                raise ValueError('different expanded-source trajectory')
            expanded=json.loads(gzip.decompress(blob))
            pure=json.loads(gzip.decompress(path.read_bytes()))
            for raw in (expanded,pure):
                if (raw['decoded_inputs_sha256'],raw['scene'],raw['object'],raw['frames'],raw['first_visible'])!=(observed,scene,obj,n,first):
                    raise ValueError('workers did not see identical public inputs')
            if pure['implementation']['python_sources']!=lock['python_sources'] or set(pure['implementation'])!=set(lock):
                raise ValueError('different pure-sensor code or extra model')
            archived.append((name,path))
            record.update(pure_sha256=digest(path),expanded_sha256=r['candidate_sha256'])
            # Older trajectories did not carry worker identity. Compare exact positions for provenance.
            old=cache/'ag-release-candidate/ycbm22_final/candidate'/name
            if old.exists():
                historical=json.loads(gzip.decompress(old.read_bytes()))
                if historical['decoded_inputs_sha256']==observed:
                    record['historical_different_positions']=sum(a!=b for a,b in zip(pure['poses'],historical['poses'],strict=True))
            if truth[obj][first] is None:
                record['status']='missing_initial_reference'
                continue
            mesh,model_sha=meshes[obj]
            if model_sha!=r['model_sha256']:
                raise ValueError('different scoring mesh')
            record.update(status='scored',model_sha256=model_sha)
            record['pure_vs_expanded']=compare_track(dict(control=expanded['poses'],candidate=pure['poses']),truth[obj],first,mesh)
            prior=record['pure_vs_expanded']['primary']['control']
            if any(abs(prior[k]-r['candidate'][k])>1e-8 for k in prior):
                raise ValueError('expanded-source reference scores differ')
            if scene in ten:
                native=DEV/'matched-t4/integrated-all-open'/scene/'control-tracks.tar.gz'
                with tarfile.open(native) as archive:
                    blob=archive.extractfile(obj+'.json.gz').read()
                if hashlib.sha256(blob).hexdigest()!=native_reference[scene,obj]['control_sha256']:
                    raise ValueError('different paired native trajectory')
                bt=json.loads(gzip.decompress(blob))
                record['pure_vs_native']=compare_track(dict(control=bt['poses'],candidate=pure['poses']),truth[obj],first,mesh)
    if not run:
        summary={}
        for comparison,enrolled in [('pure_vs_expanded',scenes),('pure_vs_native',ten)]:
            summary[comparison]={}
            for gauge in ('primary','common'):
                pairs=[(r['scene'],r['scene'],r[comparison][gauge]['control'],r[comparison][gauge]['candidate'])
                       for r in records if gauge in r.get(comparison,{})]
                summary[comparison][gauge]=publication_comparison(pairs,[(s,s) for s in enrolled])
        out=dev/'pure-sensor-comparison'/f'moving-{size}'
        out.mkdir(parents=True,exist_ok=True)
        with tarfile.open(out/'trajectories.tar.gz','w:gz') as archive:
            for name,path in archived:
                archive.add(path,arcname=name)
        (out/'scores.json').write_text(json.dumps(dict(ycbm_harness_sha256=runner_sha,summary=summary,tracks=records),
                                                 indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','repo','work','models'):
        parser.add_argument(key,type=Path)
    parser.add_argument('size',type=int,choices=(10,17))
    parser.add_argument('stage',choices=('replay','score'))
    a=parser.parse_args()
    score_panel(a.cache,a.repo,a.work,a.models,a.size,a.stage=='replay')
