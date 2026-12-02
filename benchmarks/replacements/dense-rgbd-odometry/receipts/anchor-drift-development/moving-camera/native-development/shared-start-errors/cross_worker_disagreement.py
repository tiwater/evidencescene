"""Measure whether public, first-frame-aligned tracker disagreement indicates wrong issued poses."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from changed_dex_errors import DEV, dex_frames, polar_so3, scoring_data
from score_metric_challenges import catalog_inputs


def read_pose(blob, expected):
    if hashlib.sha256(blob).hexdigest()!=expected:
        raise ValueError('trajectory identity differs')
    return json.loads(gzip.decompress(blob))


def warn(rows):
    results={}
    for arm in ('expanded','pure_sensor'):
        result={}
        for severe in (45,60,90):
            cuts={}
            for cutoff in (15,30,45):
                c=Counter()
                for f in rows:
                    error=f[arm]
                    if error is None:
                        c['abstained']+=1
                        continue
                    c['issued']+=1
                    positive=error > severe
                    if f['disagreement_deg'] is None:
                        c['unavailable']+=1
                        c['unavailable_errors']+=int(positive)
                    warning=f['disagreement_deg'] is not None and f['disagreement_deg']>cutoff
                    c[['true_negative','false_positive','false_negative','true_positive'][int(positive)*2+int(warning)]]+=1
                tp,fp,fn=c['true_positive'],c['false_positive'],c['false_negative']
                cuts[cutoff]=dict(**c,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)
            result[severe]=cuts
        results[arm]=result
    return results


def run(cache, n):
    dev=DEV/'reachable-development'
    out=dev/'pure-sensor-comparison'
    prior=json.loads((out/'scores.json').read_bytes())['tracks']
    paths={str(p.relative_to(p.parents[3])):p for p in (cache/'ag-release-candidate/dex5_final').glob('cohort*/tracks/*/*/*/*.json.gz')}
    if n==202:
        extra=json.loads((out/'all-202.json').read_bytes())['additional']
        root=cache/'pure-sensor-opened-remaining/tracks'
        paths.update({r['stream']:root/r['stream'] for r in extra})
        prior+=extra
    if len(prior)!=n or {r['stream'] for r in prior}!=paths.keys():
        raise ValueError('incomplete matched panel')
    catalog=catalog_inputs()
    tracks,meshes=[],{}
    with tarfile.open(dev/'dex-trajectories.tar.gz') as archive:
        for t in prior:
            name=t['stream']
            pure=read_pose(paths[name].read_bytes(),t['pure_sensor_sha256'])
            expanded=read_pose(archive.extractfile(name).read(),t['expanded_sha256'])
            if pure['decoded_inputs_sha256']!=expanded['decoded_inputs_sha256']:
                raise ValueError('different observation stream')
            subject,session,camera,file=name.split('/')
            key=subject,session,camera,int(file.split('.')[0])
            folder,spec=catalog[key]
            truth,mesh=scoring_data(cache,folder,*key,pure['frames'],spec,meshes)
            frames={}
            relative={}
            for arm,raw in [('expanded',expanded),('pure_sensor',pure)]:
                poses=[polar_so3(p) for p in raw['poses']]
                scored=dex_frames(poses,truth,mesh,t[arm])
                relative[arm]={}
                origin=np.linalg.inv(poses[0]) if poses[0] is not None else None
                for i,f in scored.items():
                    frames.setdefault(i,dict(frame=i))[arm]=f.get('angle_deg')
                    if f.get('angle_deg') is not None:
                        relative[arm][i]=(poses[i]@origin)[:3,:3]
            for i,f in frames.items():
                a=relative['expanded'].get(i)
                b=relative['pure_sensor'].get(i)
                f['disagreement_deg']=None if a is None or b is None else float(np.rad2deg(np.arccos(
                    np.clip((np.trace(a.T@b)-1)*.5,-1,1))))
            tracks.append(dict(stream=name,frames=list(frames.values())))
    flat=[f for t in tracks for f in t['frames']]
    path=out/f'disagreement-{n}.json.gz'
    path.write_bytes(gzip.compress(json.dumps(dict(tracks=tracks,summary=warn(flat)),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('n',type=int,choices=[170,202])
    args=parser.parse_args()
    run(args.cache,args.n)
