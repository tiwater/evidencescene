"""Replay the pure-sensor worker on the remaining opened tracks and score all 202 on identical inputs."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from cache_dex_s0 import digest
from changed_dex_errors import DEV, scoring_data
from score_metric_challenges import catalog_inputs
from score_transfer import full_score, publication_comparison


def available():
    free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    avail = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    return free >= 2048 and avail >= 3*1024*1024


def run(cache, repo, work, mode):
    dev = DEV/'reachable-development'
    out = dev/'pure-sensor-comparison'
    prior = json.loads((out/'scores.json').read_bytes())
    registered = cache/'runners-pure-sensor/frozen-workers-l4.json'
    lock = json.loads(registered.read_bytes())
    if digest(registered)!=prior['pure_worker_lock_sha256']:
        raise ValueError('different pure-sensor worker lock')
    identity = lock['workers']['sdk-cuda']
    tool = repo/'benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py'
    sources = {p.name:digest(p) for p in (repo/'evidencescene/tracking').glob('*.py')}
    for p in (tool, tool.with_name('registered_replay_backend.py'), repo/'evidencescene/primitives/bundletrack_live_input.py'):
        sources[p.name] = digest(p)
    if sources != identity['python_sources']:
        raise ValueError('local replay sources differ from the pure worker lock')
    existing={r['stream'] for r in prior['tracks']}
    index={"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r for r in json.loads((dev/'dex.json').read_bytes())['rows']}
    names=sorted(index.keys()-existing)
    if len(names)!=32 or len(existing)!=170 or len(index)!=202:
        raise ValueError('wrong opened roster')
    catalog=catalog_inputs()
    rows,meshes=[],{}
    with tarfile.open(dev/'dex-trajectories.tar.gz') as arc:
        for name in names:
            subject,session,camera,file=name.split('/')
            key=subject,session,camera,int(file.split('.')[0])
            folder,meta=catalog[key]
            reference=arc.extractfile(name).read()
            if hashlib.sha256(reference).hexdigest()!=index[name]['sha256']:
                raise ValueError('different expanded-source trajectory')
            raw=json.loads(gzip.decompress(reference))
            path=work/name
            if mode=='replay' and not path.exists():
                packet=next((cache/folder/'inputs').glob('*'+raw['archive_sha256']+'.zip'))
                if digest(packet)!=raw['archive_sha256']:
                    raise ValueError('different sensor packet')
                while not available():
                    time.sleep(5)
                env={k:v for k,v in os.environ.items() if not k.startswith('EVIDENCESCENE_')}
                env['PYTHONPATH']=str(repo)
                subprocess.run([sys.executable,str(tool),str(packet),'sdk-cuda',str(key[-1]),str(path)],
                               cwd=repo,env=env,check=True)
            current=json.loads(gzip.decompress(path.read_bytes()))
            for k in ('frames','target','archive_sha256','decoded_inputs_sha256'):
                if current[k]!=raw[k]:
                    raise ValueError('different observations')
            implementation=current['implementation']
            if implementation['python_sources']!=sources or set(implementation)!=set(identity) or implementation['backend']!=identity['backend']:
                raise ValueError('actual pure-sensor worker differs')
            if mode=='replay':
                print('verified',name,flush=True)
                continue
            truth,mesh=scoring_data(cache,folder,*key,raw['frames'],meta,meshes)
            expanded=full_score(raw['poses'],truth,mesh)
            if expanded!=index[name]['candidate']:
                raise ValueError('expanded scores differ')
            rows.append(dict(stream=name,subject=subject,session=session,grasped=index[name]['grasped'],
                             expanded=expanded,pure_sensor=full_score(current['poses'],truth,mesh),
                             pure_sensor_sha256=digest(path),expanded_sha256=index[name]['sha256'],native=index[name]['native_t4'],
                             observation_sha256=raw['decoded_inputs_sha256'],libraries=implementation['libraries']))
    if mode=='score':
        combined=prior['tracks']+rows
        summary={}
        for label,subset in [('new32',rows),('all202',combined),('grasped48',[r for r in combined if r['grasped']])]:
            summary[label]={}
            for a,b in [('pure_sensor','expanded'),('native','pure_sensor'),('native','expanded')]:
                summary[label][b+'_minus_'+a]=publication_comparison(((r['subject'],r['session'],r[a],r[b]) for r in subset),
                                                               {(r['subject'],r['session']) for r in subset})
        with tarfile.open(out/'additional-trajectories.tar.gz','w:gz') as arc:
            for name in names:
                arc.add(work/name,arcname=name)
        (out/'all-202.json').write_text(json.dumps(dict(source_170_sha256=digest(out/'scores.json'),additional=rows,summary=summary),
                                                   indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('cache','repo','work'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('mode',choices=['replay','score'])
    run(**vars(parser.parse_args()))
