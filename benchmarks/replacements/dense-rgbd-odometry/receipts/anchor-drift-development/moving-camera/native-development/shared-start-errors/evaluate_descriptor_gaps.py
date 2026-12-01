"""Collect public gap-recovery decisions before independently scoring development tracks."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from cache_dex_s0 import digest
from changed_dex_errors import scoring_data,dex_frames,polar_so3
from first_output_fallback import PC,aggregate,raw
from score_transfer import full_score
from replay_dex_observations import decode
from test_descriptor_motion import WEIGHTS,enrollment

OUT=PC/'descriptor-gap-recovery'


def collect(cache,checkout,group):
    from descriptor_gap_recovery import GapRecovery
    sys.path.insert(0,str(checkout))
    from modules.xfeat import XFeat
    weight=checkout/'weights/xfeat.pt'
    if digest(weight)!=WEIGHTS:
        raise ValueError('wrong descriptor weights')
    model=XFeat(str(weight),top_k=700,detection_threshold=.008)
    if model.dev.type!='cuda':
        raise ValueError('GPU required')
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    records=[]
    with ExitStack() as stack:
        for name,folder,input_name,original,_,_,sha in enrollment(cache,group,stack):
            target=int(name.split('/')[-1].split('.')[0])
            packet=cache/folder/'inputs'/input_name
            if digest(packet)!=original['archive_sha256']:
                raise ValueError('changed public input')
            events=[]
            with ZipFile(packet) as z:
                info=json.loads(z.read('camera.json'))
                if target not in info['object_ids'] or info['frames']!=len(original['poses']):
                    raise ValueError('different observation register')
                k=np.array(info['intrinsics'],float)
                tracker=GapRecovery(model)
                # A complete primary run cannot produce any supplemental pose.
                if any(p is None for p in original['poses']):
                    for i,pose in enumerate(original['poses']):
                        rgb=cv2.cvtColor(decode(z,f'rgb/{i:06d}.jpg',1),cv2.COLOR_BGR2RGB)
                        depth=decode(z,f'depth/{i:06d}.png',-1)
                        mask=decode(z,f'seg/{i:06d}.png',-1)==target
                        out=tracker.update(i,rgb,depth,mask,k,pose)
                        if pose is None:
                            events.append(dict(frame=i,**out))
            records.append(dict(stream=name,baseline=sha,archive_sha256=original['archive_sha256'],events=events))
            print(group,len(records),name,flush=True)
    directory=Path(__file__).parent
    sources={n:digest(directory/n) for n in ('descriptor_gap_recovery.py','first_view_descriptors.py','evaluate_descriptor_gaps.py')}
    (OUT/f'{group}-decisions.json.gz').write_bytes(gzip.compress(json.dumps(dict(weights=WEIGHTS,sources=sources,tracks=records),allow_nan=False).encode(),mtime=0))


def score(cache,group):
    file=OUT/f'{group}-decisions.json.gz'
    data=json.loads(gzip.decompress(file.read_bytes()))
    index={r['stream']:r for r in data['tracks']}
    reasons=Counter()
    records=[]
    meshes={}
    with ExitStack() as stack:
        for name,folder,_,original,meta,baseline,sha in enrollment(cache,group,stack):
            entry=index[name]
            if entry['baseline']!=sha:
                raise ValueError('different primary trajectory')
            after=list(original['poses'])
            if {i for i,p in enumerate(after) if p is None}!={e['frame'] for e in entry['events']}:
                raise ValueError('gap record incomplete')
            added=[]
            for e in entry['events']:
                reasons[e['result']]+=1
                if e['result']=='supplement':
                    added.append(e['frame'])
                    after[e['frame']]=e['pose']
            subj,scene,cam,filepart=name.split('/')
            obj=int(filepart.split('.')[0])
            truth,mesh=scoring_data(cache,folder,subj,scene,cam,obj,len(after),meta,meshes)
            if full_score(original['poses'],truth,mesh)!=baseline:
                raise ValueError('baseline score mismatch')
            measured=full_score(after,truth,mesh)
            frames=dex_frames([polar_so3(v) for v in after],truth,mesh,measured)
            records.append(dict(stream=name,subject=subj,recording=scene,before=baseline,after=measured,
                                added=[dict(frame=i,score=frames.get(i)) for i in added]))
    summary=aggregate([(r['subject'],r['recording'],r['before'],r['after']) for r in records])
    (OUT/f'{group}-scores.json').write_text(json.dumps(dict(public_sha256=digest(file),summary=summary,decisions=reasons,tracks=records),
                                                        indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('collect','score'))
    p.add_argument('group',choices=('grasped','remaining','transfer'))
    for k in ('cache','checkout'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.stage=='collect':
        collect(a.cache,a.checkout,a.group)
    else:
        score(a.cache,a.group)
