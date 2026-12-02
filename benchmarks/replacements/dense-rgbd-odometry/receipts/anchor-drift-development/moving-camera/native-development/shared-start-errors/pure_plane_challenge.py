"""Test disjoint current range planes against the initial public planar-silhouette hypothesis."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from evidencescene.tracking._grasp_reacquire import _build_tabletop_planar_prior
from cache_dex_s0 import digest
from changed_dex_errors import DEV, dex_frames, polar_so3, scoring_data
from replay_dex_observations import decode
from score_metric_challenges import catalog_inputs
from score_transfer import full_score, publication_comparison

OUTPUT=DEV/'reachable-development/pure-sensor-comparison/plane-challenge'


def planar_fit(xyz):
    if len(xyz)<12:
        return None
    rng=np.random.default_rng(3101)
    triples=xyz[rng.integers(len(xyz),size=(128,3))]
    normals=np.cross(triples[:,1]-triples[:,0],triples[:,2]-triples[:,0])
    norms=np.linalg.norm(normals,axis=1)
    keep=norms>1e-6
    if not keep.any():
        return None
    normals=normals[keep]/norms[keep,None]
    offsets=np.einsum('ij,ij->i',normals,triples[keep,0])
    near=abs(xyz@normals.T-offsets)<=.004
    filt=near[:,np.argmax(near.sum(axis=0))]
    if filt.sum()<12:
        return None
    subset=xyz[filt]
    center=subset.mean(axis=0)
    _,sigma,axes=np.linalg.svd(subset-center,full_matrices=False)
    if sigma[1]/np.sqrt(len(subset))<.008:
        return None
    return center,axes[-1]


def measure(mask, depth, k):
    core=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    y,x=np.nonzero((core>0)&(depth>0))
    fold=(x//5+y//5)%2==0
    xyz=np.c_[(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones(len(x))]*(depth[y,x,None].astype(float)*.001)
    samples=[]
    for part in (fold,~fold):
        ix=np.flatnonzero(part)
        if len(ix)>256:
            ix=ix[np.linspace(0,len(ix)-1,256,dtype=int)]
        samples.append(xyz[ix])
    fits=[planar_fit(points) for points in samples]
    if any(f is None for f in fits):
        return None
    centers=[]
    for (center,normal),held in zip(fits,reversed(samples),strict=True):
        ok=abs((held-center)@normal)<=.004
        if ok.sum()<12 or ok.mean()<.75:
            return None
        centers.append(held[ok])
    u,v=[f[1] for f in fits]
    if abs(u@v)<np.cos(np.deg2rad(10)):
        return None
    return u,v,np.median(np.concatenate(centers),axis=0)


def capture(packet, raw):
    with ZipFile(packet) as z:
        k=np.asarray(json.loads(z.read('camera.json'))['intrinsics'],dtype=float)
        mask=decode(z,'seg/000000.png',-1)==raw['target']
        depth=decode(z,'depth/000000.png',-1)
        gray=cv2.cvtColor(decode(z,'rgb/000000.jpg',1),cv2.COLOR_BGR2GRAY)
        if raw['poses'][0] is None:
            return dict(eligible=False,reason='no_initial_pose')
        origin=polar_so3(raw['poses'][0])
        prior=_build_tabletop_planar_prior(gray,mask.astype(np.uint8),depth*.001,depth,k,origin)
        if prior is None:
            return dict(eligible=False,reason='no_initial_plane')
        n0=prior['n0_cam']
        decisions=[]
        for i,pose in enumerate(raw['poses']):
            if not i or pose is None:
                continue
            mask=decode(z,f'seg/{i:06d}.png',-1)==raw['target']
            depth=decode(z,f'depth/{i:06d}.png',-1)
            current=measure(mask,depth,k)
            if current is None:
                continue
            u,v,c=current
            predicted=(polar_so3(pose)[:3,:3]@origin[:3,:3].T)@n0
            predicted/=np.linalg.norm(predicted)
            angles=np.rad2deg(np.arccos(np.clip(np.abs([predicted@u,predicted@v]),0,1)))
            row=dict(frame=i,angles_deg=angles.tolist())
            if min(angles)>35:
                if u@v<0:
                    v=-v
                direction=u+v
                direction/=np.linalg.norm(direction)
                if direction@predicted<0:
                    direction=-direction
                axis=np.cross(predicted,direction)
                size=np.linalg.norm(axis)
                angle=np.arctan2(size,predicted@direction)
                # Multiplication on the left rotates about a measured current-camera point.
                motion=np.eye(4)
                motion[:3,:3]=Rotation.from_rotvec(axis*(angle/size)).as_matrix()
                motion[:3,3]=c-motion[:3,:3]@c
                row.update(choice=(motion@np.asarray(pose)).tolist(),center=c.tolist(),normal=direction.tolist())
            decisions.append(row)
        return dict(eligible=True,first_normal=n0.tolist(),frames=decisions)


def run(cache, mode):
    cv2.setNumThreads(1)
    root=OUTPUT.parent
    a=json.loads((root/'scores.json').read_bytes())['tracks']
    b=json.loads((root/'all-202.json').read_bytes())['additional']
    if len(a+b)!=202:
        raise ValueError('wrong roster')
    catalog=catalog_inputs()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    path=OUTPUT/'public.json.gz'
    public={} if mode=='observe' else json.loads(gzip.decompress(path.read_bytes()))
    results=[]
    meshes={}
    with ExitStack() as stack:
        for rows,archive_name in ((a,'pure-sensor-170.tar.gz'),(b,'additional-trajectories.tar.gz')):
            archive=stack.enter_context(tarfile.open(root/archive_name))
            for r in rows:
                name=r['stream']
                blob=archive.extractfile(name).read()
                if hashlib.sha256(blob).hexdigest()!=r['pure_sensor_sha256']:
                    raise ValueError('changed SDK pose')
                raw=json.loads(gzip.decompress(blob))
                subject,session,camera,file=name.split('/')
                key=subject,session,camera,int(file.split('.')[0])
                folder,meta=catalog[key]
                if mode=='observe':
                    packet=next((cache/folder/'inputs').glob('*'+raw['archive_sha256']+'.zip'))
                    if digest(packet)!=raw['archive_sha256']:
                        raise ValueError('changed observations')
                    public[name]=dict(trajectory_sha256=r['pure_sensor_sha256'],**capture(packet,raw))
                    continue
                entry=public[name]
                if entry['trajectory_sha256']!=r['pure_sensor_sha256']:
                    raise ValueError('different pose stream for decisions')
                truth,mesh=scoring_data(cache,folder,*key,raw['frames'],meta,meshes)
                before=full_score(raw['poses'],truth,mesh)
                if before!=r['pure_sensor']:
                    raise ValueError('original score differs')
                poses=list(raw['poses'])
                changed=[]
                for f in entry.get('frames',[]):
                    if 'choice' in f:
                        i=f['frame'];poses[i]=f['choice'];changed.append(i)
                after=full_score(poses,truth,mesh)
                error=[dex_frames([polar_so3(p) for p in seq],truth,mesh,sc) for seq,sc in ((raw['poses'],before),(poses,after))] if changed else []
                results.append(dict(stream=name,subject=subject,session=session,grasped=r['grasped'],prior=before,trial=after,
                                    eligible=entry['eligible'],current_planes=len(entry.get('frames',[])),
                                    changed=[dict(frame=i,before=error[0].get(i),after=error[1].get(i)) for i in changed]))
    if mode=='observe':
        path.write_bytes(gzip.compress(json.dumps(public,allow_nan=False).encode(),mtime=0))
    else:
        summary=publication_comparison(((r['subject'],r['session'],r['prior'],r['trial']) for r in results),
                                      {(r['subject'],r['session']) for r in results})
        (OUTPUT/'scores.json').write_text(json.dumps(dict(public_sha256=digest(path),tracks=results,summary=summary),
                                                    indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('mode',choices=['observe','score'])
    run(**vars(p.parse_args()))
