"""Score first-view versus earlier source geometry on the already identified shared errors."""
from collections import Counter, defaultdict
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
from changed_dex_errors import polar_so3, scoring_data
from first_output_fallback import PC, raw, rows
from first_view_descriptors import agreement, apply, estimate
from prepare import render, triangles
from replay_dex_observations import decode
from score_dex_pair import MODELS
from score_metric_challenges import catalog_inputs
from true_material_bound import correspond


def consistent(depth,mask,uv):
    h,w=mask.shape
    x,y=np.rint(uv).astype(int).T
    inner=(x>=1)&(x<w-1)&(y>=1)&(y<h-1)
    x,y=x.clip(1,w-2),y.clip(1,h-2)
    z=depth[y,x].astype(float)
    hits=sum(((mask[y+dy,x+dx])&(np.abs(depth[y+dy,x+dx]-z)<=15)).astype(int)
             for dx in (-1,0,1) for dy in (-1,0,1))
    return np.where(inner&(hits>=5)&(z>=80)&(z<=4500),z*.001,0.)


def fit_motion(p,q,sd,td,k):
    f,forward=estimate(p,q,sd,p,k,np.eye(4))
    r,reverse=estimate(q,p,td,p,k,np.eye(4))
    reasons=[f,r]
    if reverse:
        reverse['center']=apply(reverse['pose'],reverse['center'])
        reverse['pose']=np.linalg.inv(reverse['pose'])
    arms=[a for a in (forward,reverse) if a is not None]
    if (forward and reverse and
        not all(agreement(forward['pose'],reverse['pose'],a['center']) for a in arms)):
        return None,reasons+['conflict']
    return (min(arms,key=lambda a:a['quality'])['pose'] if arms else None),reasons


def accuracy(proposed,truth,mesh):
    pred,reference=polar_so3(proposed),polar_so3(truth)
    relative=pred[:3,:3].T@reference[:3,:3]
    return dict(angle_deg=float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))),
                add_mm=float(1000*np.linalg.norm(apply(proposed,mesh)-apply(truth,mesh),axis=1).mean()))


def run(cache):
    cross=json.loads((PC/'shared-surface-errors.json').read_bytes())
    times=defaultdict(list)
    for row in cross['frames']:
        times[row['stream']].append(row['frame'])
    baseline={r['stream']:r for r in rows()[0]}
    catalog=catalog_inputs()
    meshes={}
    details=[]
    cv2.setNumThreads(1)
    with ExitStack() as handles:
        banks={}
        for name in ('pure-sensor-170.tar.gz','additional-trajectories.tar.gz'):
            arc=handles.enter_context(tarfile.open(PC/name))
            banks.update({n:arc for n in arc.getnames()})
        for name,frames in sorted(times.items()):
            subj,scene,cam,suffix=name.split('/')
            target=int(suffix.split('.')[0])
            item=baseline[name]
            original=raw(banks[name],name,item['pure_sensor_sha256'])
            folder,meta=catalog[subj,scene,cam,target]
            truth,mesh=scoring_data(cache,folder,subj,scene,cam,target,original['frames'],meta,meshes)
            packet,=(cache/folder/'inputs').glob('*'+original['archive_sha256']+'.zip')
            if digest(packet)!=original['archive_sha256']:
                raise ValueError('changed observations')
            shape=cache/'material-motion-audit/models'/MODELS[target-1]/'textured_simple.obj'
            vertices,faces=triangles(shape)
            gauge=np.linalg.inv(original['poses'][0])@truth[0]
            with ZipFile(packet) as z:
                k=np.array(json.loads(z.read('camera.json'))['intrinsics'])
                views={}
                def view(i):
                    if i not in views:
                        depth=decode(z,f'depth/{i:06d}.png',-1)
                        mask=decode(z,f'seg/{i:06d}.png',-1)==target
                        color=decode(z,f'rgb/{i:06d}.jpg',1)
                        surface=render(apply(truth[i],vertices),faces,k,*depth.shape)
                        views[i]=(color,mask,depth,surface)
                    return views[i]
                for i in frames:
                    row=dict(stream=name,frame=i,mesh_sha256=digest(shape),archive_sha256=original['archive_sha256'],sources={})
                    for label,j in [('origin',0)]+[(str(l),i-l) for l in (1,4,8,16,32) if i-l>=0]:
                        e={}
                        row['sources'][label]=e
                        if truth[j] is None or original['poses'][j] is None:
                            e['status']='unavailable_source'
                            continue
                        gt=truth[i]@np.linalg.inv(truth[j])
                        source=np.asarray(original['poses'][j])@gauge
                        e.update(status='tested',perfect=accuracy(gt@source,truth[i],mesh))
                        a,b=view(j),view(i)
                        p,q,_,_,rs,rt,visible=correspond(a,b,k,gt)
                        p,q=p.astype(float),q.astype(float)
                        e.update(matches=len(p),visible=visible)
                        for mode,sd,td in [('native',consistent(a[2],a[1],p),consistent(b[2],b[1],q)),
                                           ('rendered',rs*.001,rt*.001)]:
                            cv2.setRNGSeed(0)
                            pose,reasons=fit_motion(p,q,sd,td,k)
                            e[mode]=dict(reasons=reasons,
                                fit=None if pose is None else accuracy(pose@source,truth[i],mesh),
                                from_true_source=None if pose is None else accuracy(pose@truth[j],truth[i],mesh))
                    details.append(row)
    summary={}
    for label in ('origin','1','4','8','16','32','any'):
        totals=Counter()
        for row in details:
            src=list(row['sources'].values()) if label=='any' else [row['sources'].get(label,{})]
            eligible=[s for s in src if 'perfect' in s]
            totals['frames']+=1
            totals['source_issued']+=bool(eligible)
            totals['perfect_within15']+=any(s['perfect']['angle_deg']<=15 for s in eligible)
            totals['at_least16_matches']+=any(s['matches']>=16 for s in eligible)
            for mode in ('native','rendered'):
                measured=[s[mode] for s in eligible if s[mode]['fit'] is not None]
                totals[mode+'_supported']+=bool(measured)
                totals[mode+'_true_source_within15']+=any(v['from_true_source']['angle_deg']<=15 for v in measured)
                totals[mode+'_published_source_within15']+=any(v['fit']['angle_deg']<=15 for v in measured)
        summary[label]=totals
    assert len(details)==141
    (PC/'shared-material-reach.json.gz').write_bytes(gzip.compress(json.dumps(dict(summary=summary,frames=details),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    run(Path(sys.argv[1]))
