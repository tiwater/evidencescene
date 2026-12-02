"""Run and independently score direct first-view descriptor motions on the registered open cohorts."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
from cache_dex_s0 import digest
from changed_dex_errors import scoring_data, dex_frames, polar_so3
from first_output_fallback import PC, aggregate, raw, rows
from score_metric_challenges import catalog_inputs
from score_transfer import full_score
from replay_dex_observations import decode
from transfer_origin_checks import roster as transfer_roster

WEIGHTS='0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b'


def enrollment(cache,group,stack):
    if group=='transfer':
        archived=PC/'origin-check-transfer'
        manifest={r['stream']:r for r in json.loads((archived/'manifest.json').read_bytes())['tracks']}
        scores={r['stream']:r for r in json.loads((archived/'scores.json').read_bytes())['tracks']}
        arc=stack.enter_context(tarfile.open(archived/'trajectories.tar.gz'))
        for folder,r,target,name in transfer_roster(cache):
            trial=manifest[name]
            original=raw(arc,'isolated/'+name,trial['isolated'])
            yield name,folder,r['filename'],original,scores[name],scores[name]['primary'],trial['isolated']
        return
    arcs={}
    for file in ('pure-sensor-170.tar.gz','additional-trajectories.tar.gz'):
        arc=stack.enter_context(tarfile.open(PC/file))
        arcs.update({n:arc for n in arc.getnames()})
    catalog=catalog_inputs()
    for r in rows()[0]:
        if (group=='grasped')!=r['grasped']:
            continue
        name=r['stream']
        subj,session,cam,file=name.split('/')
        folder,meta=catalog[subj,session,cam,int(file.split('.')[0])]
        original=raw(arcs[name],name,r['pure_sensor_sha256'])
        packet,=(cache/folder/'inputs').glob('*'+original['archive_sha256']+'.zip')
        yield name,folder,packet.name,original,meta,r['pure_sensor'],r['pure_sensor_sha256']


def collect(cache,checkout,group,work):
    from first_view_descriptors import challenge,target_features
    import torch
    sys.path.insert(0,str(checkout))
    from modules.xfeat import XFeat

    weights=checkout/'weights/xfeat.pt'
    if digest(weights)!=WEIGHTS:
        raise ValueError('unregistered descriptor weights')
    model=XFeat(str(weights),top_k=700,detection_threshold=.008)
    if model.dev.type!='cuda':
        raise ValueError('GPU required')
    cv2.setNumThreads(1)
    files=[checkout/'modules'/n for n in ('xfeat.py','model.py','interpolator.py')]
    files+=[Path(__file__),Path(__file__).with_name('first_view_descriptors.py')]
    identity={p.name:digest(p) for p in files}
    panel=[]
    with ExitStack() as stack:
        for name,folder,input_name,original,_,_,sha in enrollment(cache,group,stack):
            target=int(name.split('/')[-1].split('.')[0])
            packet=cache/folder/'inputs'/input_name
            dest=work/group/name
            if digest(packet)!=original['archive_sha256']:
                raise ValueError('different public input')
            if dest.exists():
                saved=json.loads(gzip.decompress(dest.read_bytes()))
                if saved['sources']!=identity or saved['baseline']!=sha or saved['archive']!=original['archive_sha256']:
                    raise ValueError(f'changed trial for {name}')
            else:
                events=[]
                with ZipFile(packet) as z:
                    info=json.loads(z.read('camera.json'))
                    k=np.asarray(info['intrinsics'],float)
                    poses=original['poses']
                    if target not in info['object_ids'] or info['frames']!=len(poses):
                        raise ValueError('different camera-object stream')
                    for i,p in enumerate(poses):
                        if poses[0] is None or p is None:
                            events.append(dict(result='no_initial_gauge' if poses[0] is None else 'primary_missing'))
                            continue
                        if i and not banks:
                            events.append(dict(result='no_first_features'))
                            continue
                        rgb=cv2.cvtColor(decode(z,f'rgb/{i:06d}.jpg',1),cv2.COLOR_BGR2RGB)
                        mask=decode(z,f'seg/{i:06d}.png',-1)==target
                        depth=decode(z,f'depth/{i:06d}.png',-1)
                        if i==0:
                            banks=target_features(model,rgb,depth,mask,(0,1,2,3))
                            events.append(dict(result='initial_view',features=[len(a.pixels) for a in banks]))
                            continue
                        cv2.setRNGSeed(0)
                        current=target_features(model,rgb,depth,mask,(0,))
                        events.append(challenge(banks,current,k,np.asarray(p)@np.linalg.inv(poses[0])))
                saved=dict(stream=name,baseline=sha,archive=original['archive_sha256'],sources=identity,
                           weights=WEIGHTS,events=events)
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(json.dumps(saved,allow_nan=False).encode(),mtime=0))
                tmp.replace(dest)
            panel.append(dict(stream=name,sha256=digest(dest)))
            print(group,len(panel),name,flush=True)
    expected={'grasped':48,'remaining':154,'transfer':60}[group]
    if len(panel)!=expected:
        raise ValueError('incomplete registered panel')
    out=PC/'first-view-descriptors'/group
    out.mkdir(parents=True,exist_ok=True)
    with tarfile.open(out/'public-decisions.tar.gz','w:gz') as arc:
        for entry in panel:
            arc.add(work/group/entry['stream'],arcname=entry['stream'])
    (out/'manifest.json').write_text(json.dumps(dict(weights=WEIGHTS,sources=identity,tracks=panel),indent=2)+'\n')


def score(cache,group):
    out=PC/'first-view-descriptors'/group
    enrolled={r['stream']:r['sha256'] for r in json.loads((out/'manifest.json').read_bytes())['tracks']}
    shared=json.loads((PC/'shared-surface-errors.json').read_bytes())
    shared={(r['stream'],r['frame']) for r in shared['frames']}
    records=[]
    counts,reasons,shared_reasons=Counter(),Counter(),Counter()
    meshes={}
    with ExitStack() as stack:
        arc=stack.enter_context(tarfile.open(out/'public-decisions.tar.gz'))
        for name,folder,_,original,meta,reference,sha in enrollment(cache,group,stack):
            trial=raw(arc,name,enrolled[name])
            if trial['baseline']!=sha or trial['archive']!=original['archive_sha256']:
                raise ValueError('unpaired SDK evidence')
            subj,scene,cam,file=name.split('/')
            target=int(file.split('.')[0])
            obs=original['poses']
            before=list(obs)
            after=list(obs)
            truth,mesh=scoring_data(cache,folder,subj,scene,cam,target,len(obs),meta,meshes)
            baseline=full_score(before,truth,mesh)
            if baseline!=reference:
                raise ValueError('source scoring drift')
            first=obs[0]
            for i,(e,p) in enumerate(zip(trial['events'],obs,strict=True)):
                reasons[e['result']]+=1
                if (name,i) in shared:
                    shared_reasons[e['result']]+=1
                if e['result']=='replace':
                    if first is None or p is None:
                        raise ValueError('unexpected new pose')
                    after[i]=(np.array(e['fit'])@first).tolist()
            measured=full_score(after,truth,mesh)
            fa,fb=[dex_frames([polar_so3(p) for p in poses],truth,mesh,s) for poses,s in [(before,baseline),(after,measured)]]
            changes=[]
            for i,e in enumerate(trial['events']):
                if e['result']=='replace' and i in fa:
                    changes.append(dict(frame=i,before=fa[i],after=fb[i]))
                    counts['improved' if fb[i]['add_mm']<fa[i]['add_mm'] else 'worsened']+=1
                    counts['was_over45']+=fa[i]['angle_deg']>45
                    counts['became_over45']+=fb[i]['angle_deg']>45
            records.append(dict(stream=name,subject=subj,recording=scene,before=baseline,after=measured,changes=changes))
    summary=aggregate([(r['subject'],r['recording'],r['before'],r['after']) for r in records])
    (out/'scores.json').write_text(json.dumps(dict(summary=summary,decisions=reasons,changed_counts=counts,
                               decisions_on_shared_errors=shared_reasons,tracks=records),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('collect','score'))
    p.add_argument('group',choices=('grasped','remaining','transfer'))
    for k in ('cache','checkout','work'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.stage=='collect':
        collect(a.cache,a.checkout,a.group,a.work)
    else:
        score(a.cache,a.group)
