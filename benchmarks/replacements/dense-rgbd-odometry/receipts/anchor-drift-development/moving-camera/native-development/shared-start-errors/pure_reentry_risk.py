"""Check the accuracy of output whose last re-entry has no subsequent origin-assisted recovery."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from cache_dex_s0 import digest
from changed_dex_errors import DEV, dex_frames, polar_so3, scoring_data
from score_metric_challenges import catalog_inputs


def flags(events, poses, code, minimum_gap):
    gap=0
    seen=False
    uncertain=False
    frames=[]
    for i,(f,pose) in enumerate(zip(events,poses,strict=True)):
        if f['frame']!=i:
            raise ValueError('wrong observation order')
        if pose is None:
            gap+=1
            continue
        if seen and gap>=minimum_gap:
            uncertain=True
        seen=True
        gap=0
        sha=hashlib.sha256(np.asarray(pose,dtype='<f8').tobytes()).hexdigest()
        cleared_by=None
        for e in f['events']:
            if (e['method']!='PureSensorGraspController.step_rgbd' or e['variable']!='pose' or
                e['matrix_sha256']!=sha or e['line'] is None):
                continue
            assignment=code[e['line']-1].strip()
            if assignment in ('pose = self._origin_rec[5].copy()','pose = c_ref','pose = p_pl','pose = p_cyl'):
                uncertain=False
                cleared_by=assignment
        frames.append(dict(frame=i,flag=uncertain,origin_assignment=cleared_by))
    return frames


def run(cache,repo,work,count=48):
    base=DEV/'reachable-development/pure-sensor-comparison'
    out=base/('reentry-risk' if count==48 else 'reentry-risk-202')
    out.mkdir(exist_ok=True)
    source=repo/'evidencescene/tracking/_grasp_reacquire.py'
    registered=json.loads((cache/'runners-pure-sensor/frozen-workers-l4.json').read_bytes())['workers']['sdk-cuda']
    if digest(source)!=registered['python_sources'][source.name]:
        raise ValueError('changed executed source')
    code=source.read_text().splitlines()
    a=json.loads((base/'scores.json').read_bytes())['tracks']
    b=json.loads((base/'all-202.json').read_bytes())['additional']
    roster={r['stream']:r for r in a+b if count==202 or r['grasped']}
    additional={r['stream'] for r in b}
    enrolled=json.loads((work/f'index-{count}.json').read_bytes())
    if len(roster)!=count or {v['stream'] for v in enrolled}!=roster.keys():
        raise ValueError('incomplete traced cohort')
    catalog=catalog_inputs()
    tracks,meshes=[],{}
    with ExitStack() as stack:
        archives={new:stack.enter_context(tarfile.open(base/name)) for new,name in
                  [(False,'pure-sensor-170.tar.gz'),(True,'additional-trajectories.tar.gz')]}
        trace_archive=stack.enter_context(tarfile.open(out/'decision-history.tar.gz','w:gz'))
        for trace in enrolled:
            name=trace['stream']
            r=roster[name]
            blob=archives[name in additional].extractfile(name).read()
            if hashlib.sha256(blob).hexdigest()!=r['pure_sensor_sha256'] or trace['trajectory_sha256']!=r['pure_sensor_sha256']:
                raise ValueError('wrong reference poses')
            raw=json.loads(gzip.decompress(blob))
            if digest(work/name)!=trace['sha256']:
                raise ValueError('different source trace')
            trace_archive.add(work/name,arcname=name)
            events=json.loads(gzip.decompress((work/name).read_bytes()))
            public={n:flags(events,raw['poses'],code,n) for n in (1,4,8)}
            subject,session,camera,file=name.split('/')
            key=subject,session,camera,int(file.split('.')[0])
            folder,meta=catalog[key]
            truth,mesh=scoring_data(cache,folder,*key,raw['frames'],meta,meshes)
            labeled=dex_frames([polar_so3(p) for p in raw['poses']],truth,mesh,r['pure_sensor'])
            rows=[]
            for f in public[4]:
                i=f['frame']
                if i in labeled and 'angle_deg' in labeled[i]:
                    rows.append(dict(frame=i,error_deg=labeled[i]['angle_deg'],credit=labeled[i]['credit'],
                                     flags=[n for n,values in public.items() if any(v['frame']==i and v['flag'] for v in values)],
                                     origin_assignment=f['origin_assignment']))
            tracks.append(dict(**trace,frames=rows))
    all_rows=[f for t in tracks for f in t['frames']]
    summary={}
    for n in (1,4,8):
        warned=[f for f in all_rows if n in f['flags']]
        summary[n]=dict(issued=len(all_rows),flagged=len(warned),mean_flagged_credit=np.mean([f['credit'] for f in warned]) if warned else None,
                        errors={cut:dict(total=sum(f['error_deg']>cut for f in all_rows),
                                         caught=sum(f['error_deg']>cut for f in warned)) for cut in (30,45,60,90)})
    (out/'scores.json').write_text(json.dumps(dict(source_sha256=digest(source),summary=summary,tracks=tracks),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','repo','work'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--count',type=int,choices=(48,202),default=48)
    run(**vars(parser.parse_args()))
