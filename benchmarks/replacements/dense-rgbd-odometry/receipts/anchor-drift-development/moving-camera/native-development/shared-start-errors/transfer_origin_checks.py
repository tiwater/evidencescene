"""Independent development transfer of the two fixed controllers to eight other recordings."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from first_output_fallback import PC, aggregate, rows
from pure_sensor_remaining import available
from score_dex_pair import MODELS
from score_transfer import full_score

PLANS = {
    'verified-range-transfer':'78f291344a87b0f37b4a8de1f5be148297bf25bf661318cdc9c6ce970aa8577d',
    'dex-reciprocal-foreground-transfer':'ee2a8b9073c0853dbe04c1c5294a8f299b3d6d6df4f241987bc9750702d0b1d0',
}
PRIM = 'b987bc13d62189a51d0f6aad0bdc1843faba1b71'
ALT = '4ba9f45c38a6e9029f0aa7f82ae79c3e8b40ec91'
OUT = PC/'origin-check-transfer'


def roster(cache):
    seen = {r['session'] for r in rows()[0]}
    items = []
    for folder, sha in PLANS.items():
        plan = cache/folder/'plan.json'
        if digest(plan)!=sha:
            raise ValueError('changed transfer enrollment')
        for r in json.loads(plan.read_bytes()):
            if r['session'] in seen or r['subject'] not in ('20200709-subject-01','20200813-subject-02'):
                raise ValueError('not a disjoint development recording')
            for target in r['objects']:
                name = f"{r['subject']}/{r['session']}/{r['camera']}/{target}.json.gz"
                items.append((folder,r,target,name))
    if len(items)!=60 or len({r['session'] for _,r,_,_ in items})!=8:
        raise ValueError('incomplete enrollment')
    return items


def collect(cache, work, primary, secondary):
    for repo,rev in [(primary,PRIM),(secondary,ALT)]:
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=rev:
            raise ValueError('wrong SDK revision')
        subprocess.run(['git','diff','--exit-code','HEAD','--','evidencescene','benchmarks'],cwd=repo,check=True)
    bench = primary/'benchmarks/replacements/dense-rgbd-odometry'
    other = secondary/'evidencescene/tracking/multiview_rgbd.py'
    env = {k:v for k,v in os.environ.items() if not k.startswith('EVIDENCESCENE_')}
    env['PYTHONPATH'] = os.pathsep.join((str(primary),str(bench)))
    entries = []
    for folder,r,target,name in roster(cache):
        packet = cache/folder/'inputs'/r['filename']
        src = packet.stem.rsplit('-',1)[1]
        if digest(packet)!=src:
            raise ValueError('different observations')
        trace, normal, isolated = [work/k/name for k in ('trace','primary','isolated')]
        for f in (trace,normal,isolated):
            f.parent.mkdir(parents=True,exist_ok=True)
        while not available():
            time.sleep(5)
        harness = str(bench/'replay_dex_observations.py')
        if not trace.exists() or not normal.exists():
            subprocess.run([sys.executable,str(Path(__file__).with_name('origin_checked_alternative.py')),'worker',
                            str(other),str(trace),harness,str(packet),'sdk-cuda',str(target),str(normal)],env=env,cwd=primary,check=True)
        if not isolated.exists():
            subprocess.run([sys.executable,harness,str(packet),'sdk-cuda',str(target),str(isolated)],env=env,cwd=primary,check=True)
        a,b,events = [json.loads(gzip.decompress(f.read_bytes())) for f in (normal,isolated,trace)]
        if (a['poses']!=b['poses'] or a['poses']!=[e['primary'] for e in events] or a['frames']!=r['frames']
            or a['archive_sha256']!=b['archive_sha256'] or a['archive_sha256']!=src
            or a['decoded_inputs_sha256']!=b['decoded_inputs_sha256'] or a['implementation']!=b['implementation']):
            raise ValueError(f'paired execution changed inputs or ordinary tracking for {name}')
        entries.append(dict(stream=name,trace=digest(trace),isolated=digest(isolated),archive_sha256=src,
                            decoded_inputs_sha256=b['decoded_inputs_sha256']))
        print('verified',len(entries),name,flush=True)
    OUT.mkdir(exist_ok=True)
    with tarfile.open(OUT/'trajectories.tar.gz','w:gz') as arc:
        for e in entries:
            for key in ('trace','isolated'):
                arc.add(work/key/e['stream'],arcname=key+'/'+e['stream'])
    (OUT/'manifest.json').write_text(json.dumps(dict(primary=PRIM,secondary=ALT,cohorts=PLANS,tracks=entries),indent=2)+'\n')


def score(cache):
    manifest = json.loads((OUT/'manifest.json').read_bytes())
    enrolled = {e['stream']:e for e in manifest['tracks']}
    meshes, records = {}, []
    flags = {k:Counter() for k in (1,4)}
    with tarfile.open(OUT/'trajectories.tar.gz') as arc:
        from first_output_fallback import raw
        for folder,r,target,name in roster(cache):
            entry = enrolled[name]
            events = raw(arc,'trace/'+name,entry['trace'])
            poses = [e['primary'] for e in events]
            after = [e['secondary'] if e['select_secondary'] else e['primary'] for e in events]
            if [p is None for p in after]!=[p is None for p in poses]:
                raise ValueError('altered primary coverage')
            m = json.loads((cache/folder/'data'/r['subject']/'manifest.json').read_bytes())
            geometry = dict(action_sha256=m['actions'][r['session']],
                            model_sha256=digest(cache/folder/'models'/MODELS[target-1]/'points.xyz'))
            truth,mesh = scoring_data(cache,folder,r['subject'],r['session'],r['camera'],target,r['frames'],geometry,meshes)
            result = {k:full_score(p,truth,mesh) for k,p in [('primary',poses),('alternative',[e['secondary'] for e in events]),('selected',after)]}
            frames = dex_frames([polar_so3(p) for p in poses],truth,mesh,result['primary'])
            changed = [i for i,(a,b) in enumerate(zip(after,poses,strict=True)) if a!=b]
            for cutoff,counts in flags.items():
                for i,v in frames.items():
                    if 'angle_deg' not in v:
                        continue
                    gap = events[i]['primary_gap']
                    flagged = bool(gap and gap['unissued_observations']>=cutoff)
                    counts['issued']+=1
                    counts['flagged']+=flagged
                    for deg in (45,90):
                        error = v['angle_deg']>deg
                        counts[f'errors_over_{deg}']+=error
                        counts[f'caught_over_{deg}']+=error and flagged
            records.append(dict(stream=name,subject=r['subject'],session=r['session'],**geometry,changed=changed,**result))
    summary = {k:aggregate([(r['subject'],r['session'],r['primary'],r[k]) for r in records])
               for k in ('alternative','selected')}
    (OUT/'scores.json').write_text(json.dumps(dict(summary=summary,flags=flags,tracks=records),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('collect','score'))
    for k in ('cache','work','primary','secondary'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.stage=='collect':
        collect(a.cache,a.work,a.primary,a.secondary)
    else:
        score(a.cache)
