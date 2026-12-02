"""Estimate a first-view cylinder axis without labels; score an ideal 1-D twist only offline."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from cache_dex_s0 import digest
from changed_dex_errors import scoring_data, polar_so3
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score


def sample_normals(rgbd, mask, k):
    depth = rgbd.astype(float)*.001
    y,x = np.nonzero(cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0))
    by_cell = (y//3)*((depth.shape[1]+2)//3)+x//3
    _, first = np.unique(by_cell,return_index=True)
    x,y = x[first],y[first]
    if not len(x):
        return np.empty((0,3)),np.empty((0,3)),np.empty(0,bool)
    dy,dx=np.mgrid[-2:3,-2:3].reshape(2,-1)
    xx,yy=x[:,None]+dx,y[:,None]+dy
    z=depth[yy,xx]
    valid=(z>0)&(np.abs(z-depth[y,x,None])<.012)
    n=valid.sum(1)
    xyz=np.stack(((xx-k[0,2])/k[0,0]*z,(yy-k[1,2])/k[1,1]*z,z),axis=-1)
    center=(xyz*valid[:,:,None]).sum(1)/np.maximum(1,n[:,None])
    delta=(xyz-center[:,None,:])*valid[:,:,None]
    cov=delta.transpose(0,2,1)@delta/np.maximum(1,n[:,None,None])
    values,axes=np.linalg.eigh(cov)
    normals=axes[:,:,0]
    normals*=np.where((normals*center).sum(1)>0,-1,1)[:,None]
    keep=(n>=16)&(values[:,0]<.0025**2)&(values[:,1]>.0007**2)&(values[:,0]<.25*values[:,1])
    return center[keep],normals[keep],((x[keep]//7+2*(y[keep]//7))%4<2)


def support(points,normals,v,center,radius):
    delta=points-center
    radial=delta-np.outer(delta@v,v)
    lengths=np.linalg.norm(radial,axis=1)
    aligned=(radial*normals).sum(1)>.94*lengths
    return aligned&(np.abs(lengths-radius)<.004)&(abs(normals@v)<.30)


def fit(points,normals):
    if len(points)<24:
        return None
    rng=np.random.default_rng(3101)
    ia,ib=rng.integers(len(points),size=(384,2)).T
    best=None
    for i,j in zip(ia,ib,strict=True):
        na,nb=normals[i],normals[j]
        v=np.cross(na,nb)
        norm=np.linalg.norm(v)
        if norm<.55:
            continue
        v/=norm
        nd=na-nb
        radius=(points[i]-points[j])@nd/(nd@nd)
        if not .005<=radius<=.25:
            continue
        center=(points[i]+points[j]-radius*(na+nb))/2
        good=support(points,normals,v,center,radius)
        size=good.sum()
        if size>=12 and (best is None or size>best[0]):
            best=size,good
    if best is None:
        return None
    p,n=points[best[1]],normals[best[1]]
    v=np.linalg.eigh(n.T@n)[1][:,0]
    n=n-np.outer(n@v,v)
    n/=np.maximum(1e-9,np.linalg.norm(n,axis=1,keepdims=True))
    transverse=p-np.outer(p@v,v)
    nc,pc=n-n.mean(0),transverse-transverse.mean(0)
    radius=(pc*nc).sum()/max(1e-9,(nc*nc).sum())
    if not .005<=radius<=.25:
        return None
    return v,(p-radius*n).mean(0),radius


def validate(points,normals,model):
    axis,center,radius=model
    good=support(points,normals,axis,center,radius)
    if good.sum()<12 or good.mean()<.30:
        return None
    n=normals[good]
    axial_span=np.ptp(np.percentile(points[good]@axis,[5,95]))
    arc=float(np.degrees(np.arccos(np.clip(np.percentile(n@n.T,10),-1,1))))
    if arc<40 or axial_span<.020:
        return None
    return dict(support=float(good.mean()),count=int(good.sum()),arc_deg=arc,axial_span_m=float(axial_span))


def observe(packet,raw):
    if digest(packet)!=raw["archive_sha256"]:
        raise ValueError("public packet changed")
    with ZipFile(packet) as z:
        k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"],dtype=float)
        frame=decode(z,"depth/000000.png",-1)
        mask=decode(z,"seg/000000.png",-1)==raw["target"]
    p,n,fold=sample_normals(frame,mask,k)
    result=dict(counts=[int(fold.sum()),int((~fold).sum())],models=[],accepted=False)
    if raw["poses"][0] is None:
        return result
    models=[]
    for part in (fold,~fold):
        m=fit(p[part],n[part])
        if m is None:
            return result
        metrics=validate(p[~part],n[~part],m)
        result["models"].append(dict(axis=m[0].tolist(),center=m[1].tolist(),radius=float(m[2]),validation=metrics))
        if metrics is None:
            return result
        models.append(m)
    (v,a,r),(w,b,s)=models
    angle=np.degrees(np.arccos(np.clip(abs(v@w),0,1)))
    lateral=max(np.linalg.norm(np.cross(v,a-b)),np.linalg.norm(np.cross(w,a-b)))
    result.update(agreement_deg=float(angle),agreement_m=float(lateral),accepted=bool(angle<=5 and lateral<=.010 and abs(r-s)<=.005))
    return result


def ideal_angles(raw,truth,cylinder):
    # Project the true rigid orientation onto the one-dimensional right-action subgroup.
    # Select by orientation only, then measure its actual effect on the full correspondence ADD.
    source=np.asarray(raw["poses"][0])
    axis=np.linalg.solve(source[:3,:3],cylinder["axis"])
    axis/=np.linalg.norm(axis)
    center=np.linalg.solve(source,np.r_[cylinder["center"],1])[:3]
    u=np.eye(3)[np.argmin(np.abs(axis))]
    u=u-axis*(u@axis)
    u/=np.linalg.norm(u)
    v=np.cross(axis,u)
    poses=list(raw["poses"])
    angles=[]
    for i,issued in enumerate(poses):
        if i==0 or issued is None or truth[i] is None:
            continue
        ideal=truth[i]@np.linalg.inv(truth[0])@source
        basis=polar_so3(issued)[:3,:3].T@ideal[:3,:3]
        angle=np.arctan2(v@basis@u-u@basis@v,u@basis@u+v@basis@v)
        rot=Rotation.from_rotvec(angle*axis).as_matrix()
        correction=np.eye(4)
        correction[:3,:3]=rot
        correction[:3,3]=center-rot@center
        poses[i]=(issued@correction).tolist()
        angles.append([i,float(np.rad2deg(angle))])
    return poses,angles


def run(cache,work,mode):
    base=HERE.parents[2]/"reciprocal-fresh/reachable-sdk"
    rows={r["stream"]:r for r in json.loads((base/"verified.json").read_bytes())["rows"] if r["group"]=="opened"}
    catalog=catalog_inputs()
    meshes,results={},[]
    frozen={} if mode=="observe" else {r["stream"]:r for r in json.loads((work/"public.json").read_bytes())}
    with tarfile.open(base/"trajectories.tar.gz") as archive:
        for name,spec in rows.items():
            blob=archive.extractfile("trial/opened/"+name).read()
            if hashlib.sha256(blob).hexdigest()!=spec["sha256"]:
                raise ValueError("trajectory changed")
            raw=json.loads(gzip.decompress(blob))
            subject,session,camera,file=name.split("/")
            key=subject,session,camera,int(file.split(".")[0])
            folder,ref=catalog[key]
            if mode=="observe":
                packet=next((cache/folder/"inputs").glob("*"+raw["archive_sha256"]+".zip"))
                results.append(dict(stream=name,trajectory_sha256=spec["sha256"],sensor=observe(packet,raw)))
                continue
            observation=frozen[name]
            if observation["trajectory_sha256"]!=spec["sha256"]:
                raise ValueError("different sensor fit")
            record=dict(**observation,parent=spec["trial"])
            if observation["sensor"]["accepted"]:
                truth,mesh=scoring_data(cache,folder,*key,raw["frames"],ref,meshes)
                if full_score(raw["poses"],truth,mesh)!=spec["trial"]:
                    raise ValueError("score mismatch")
                poses,angles=ideal_angles(raw,truth,observation["sensor"]["models"][0])
                record.update(ideal=full_score(poses,truth,mesh),angles=angles)
            results.append(record)
    if len(results)!=48:
        raise ValueError("incomplete enrollment")
    path=work/("public.json" if mode=="observe" else "twist-scores.json")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("mode",choices=["observe","score"])
    args=p.parse_args()
    run(**vars(args))
