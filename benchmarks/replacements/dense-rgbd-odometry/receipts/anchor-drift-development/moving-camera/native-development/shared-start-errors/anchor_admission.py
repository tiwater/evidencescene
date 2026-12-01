"""Replay every open stream reachable by the four-frame object-anchor admission rule."""
import argparse
from contextlib import ExitStack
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

from cache_dex_s0 import digest
from changed_dex_errors import DEV, scoring_data
from first_output_fallback import PC, BASE, rows, raw, aggregate
from pure_sensor_remaining import available
from pure_sensor_moving import DEV_SOURCES
from score_metric_challenges import catalog_inputs
from score_transfer import full_score
from score_ycbm_common_start import compare_track, read_meshes, read_references

REVISION = '4ba9f45c38a6e9029f0aa7f82ae79c3e8b40ec91'


def longest_gap(poses):
    issued = [i for i,p in enumerate(poses) if p is not None]
    return max((b-a-1 for a,b in zip(issued,issued[1:])),default=0)


def run(cache, repo, work, models):
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() != REVISION:
        raise ValueError('changed experimental revision')
    bench = repo/'benchmarks/replacements/dense-rgbd-odometry'
    lock = json.loads((cache/'runners-pure-sensor/frozen-workers-l4.json').read_bytes())['workers']['sdk-cuda']
    sources = dict(lock['python_sources'])
    for name in ('_grasp_reacquire.py','multiview_rgbd.py'):
        git = subprocess.check_output(['git','show',f'{REVISION}:evidencescene/tracking/{name}'],cwd=repo)
        sources[name] = hashlib.sha256(git).hexdigest()
    env = {k:v for k,v in os.environ.items() if not k.startswith('EVIDENCESCENE_')}
    env['PYTHONPATH'] = os.pathsep.join((str(repo),str(bench)))
    dex, moving = rows()
    out = PC/'anchor-admission'
    out.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True,parents=True)
    catalog = catalog_inputs()
    references = {(r['scene'],r['object']):r for r in json.loads((BASE/'ycbm-native-ten.json').read_bytes())['tracks']}
    mesh_ycb = read_meshes(models,{r['object'] for r in moving if r['first_visible'] is not None})
    score_rows, summaries = {}, {}
    native, mesh_dex, truth_ycb = {}, {}, {}
    with ExitStack() as stack:
        archives = {}
        for logfile in ('pure-sensor-170.tar.gz','additional-trajectories.tar.gz','moving-17/trajectories.tar.gz'):
            arc = stack.enter_context(tarfile.open(PC/logfile))
            archives.update({k:arc for k in arc.getnames()})
        artifacts = []
        for dataset, cohort in [('dex',dex),('moving',moving)]:
            records = []
            control_run = False
            for r in cohort:
                if dataset=='dex':
                    name = r['stream']
                    subject,scene,cam,file = name.split('/')
                    obj = int(file.split('.')[0])
                    folder,meta = catalog[subject,scene,cam,obj]
                    sha = r['pure_sensor_sha256']
                else:
                    scene,obj = r['scene'],r['object']
                    name = f'{scene}/{obj}.json.gz'
                    if r['first_visible'] is None:
                        records.append(dict(stream=name,status='never_visible'))
                        continue
                    sha = r['pure_sha256']
                    data, = [cache/f/'data' for f in DEV_SOURCES if (cache/f/'data/inputs'/scene).is_dir()]
                original = raw(archives[name],name,sha)
                gap = longest_gap(original['poses'])
                # Also execute a branch-ineligible stream as a negative control.
                replay = gap >= 4 or (not control_run and gap == 0)
                trial = original
                record = dict(stream=name,source_sha256=sha,max_gap=gap,replayed=replay)
                if replay:
                    path = work/dataset/name
                    if dataset == 'dex':
                        packet, = (cache/folder/'inputs').glob('*'+original['archive_sha256']+'.zip')
                        cmd = [str(bench/'replay_dex_observations.py'),str(packet),'sdk-cuda',str(obj),str(path)]
                    else:
                        group = re.sub(r'_[a-z]+$','',scene)
                        cmd = [str(bench/'ycbm_validation.py'),'--development-group',group,'run',str(data/'inputs'),str(work/dataset),
                               '--scene',scene,'--target',obj,'--backend','sdk-cuda','--measure-resources']
                    if not path.exists():
                        while not available():
                            time.sleep(5)
                        subprocess.run([sys.executable,*cmd],cwd=repo,env=env,check=True)
                    trial = json.loads(gzip.decompress(path.read_bytes()))
                    if (trial['implementation']['python_sources'] != sources or
                        trial['frames'] != original['frames'] or
                        trial['decoded_inputs_sha256'] != original['decoded_inputs_sha256']):
                        raise ValueError(f'changed source or observation {name}')
                    if gap==0:
                        control_run = True
                        if trial['poses'] != original['poses']:
                            raise ValueError(f'negative control changed {name}')
                    record['trial_sha256'] = digest(path)
                    artifacts.append((path,dataset+'/'+name))
                record['changed'] = [i for i,(a,b) in enumerate(zip(original['poses'],trial['poses'],strict=True)) if a!=b]
                if dataset=='dex':
                    truth,mesh = scoring_data(cache,folder,subject,scene,cam,obj,trial['frames'],meta,mesh_dex)
                    if full_score(original['poses'],truth,mesh) != r['pure_sensor']:
                        raise ValueError('changed original Dex score')
                    record.update(subject=subject,session=scene,pure=r['pure_sensor'],native=r['native'],
                                  trial=full_score(trial['poses'],truth,mesh))
                else:
                    if scene not in truth_ycb:
                        truth_ycb[scene] = read_references(data/'truth'/scene,trial['frames'])
                    truth = truth_ycb[scene][obj]
                    mesh, model_hash = mesh_ycb[obj]
                    if model_hash != r['model_sha256']:
                        raise ValueError('changed moving-camera mesh')
                    arms = dict(pure=original)
                    if (scene,obj) in references:
                        if scene not in native:
                            native[scene] = stack.enter_context(tarfile.open(DEV/'matched-t4/integrated-all-open'/scene/'control-tracks.tar.gz'))
                        arms['native'] = raw(native[scene],obj+'.json.gz',references[scene,obj]['control_sha256'])
                    for label, item in arms.items():
                        if item['decoded_inputs_sha256'] != original['decoded_inputs_sha256']:
                            raise ValueError('different moving-camera input')
                        record[label] = compare_track(dict(control=item['poses'],candidate=trial['poses']),truth,r['first_visible'],mesh)
                    record.update(scene=scene,object=obj)
                records.append(record)
                if replay:
                    print(dataset,name,'gap',gap,'changed',len(record['changed']),flush=True)
            score_rows[dataset] = records
            if not control_run:
                raise ValueError('missing unchanged replay')
        with tarfile.open(out/'replayed-trajectories.tar.gz','w:gz') as arc:
            for path,name in artifacts:
                arc.add(path,arcname=name)
    for baseline in ('pure','native'):
        summaries['dex_vs_'+baseline] = aggregate([(r['subject'],r['session'],r[baseline],r['trial']) for r in score_rows['dex']])
        for gauge in ('primary','common'):
            group = [(r['scene'],r['scene'],r[baseline][gauge]['control'],r[baseline][gauge]['candidate'])
                     for r in score_rows['moving'] if gauge in r.get(baseline,{})]
            summaries[f'moving_{gauge}_vs_{baseline}'] = aggregate(group)
    (out/'scores.json').write_text(json.dumps(dict(revision=REVISION,summary=summaries,tracks=score_rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('cache','repo','work','models'):
        p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
