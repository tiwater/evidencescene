"""Fit two disjoint earlier camera-view groups using only measured pixels on an unresolved observation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.tracking._reciprocal_foreground_pose import disagreement
from evidencescene.tracking._temporal_bearing_pose import pose_fit, project
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison


def lift(uv,z,k):
    return np.c_[uv,np.ones(len(z))]@np.linalg.inv(k).T*(z[:,None]*.001)


def solve(sources,captures,poses,k):
    sources=[j for j in sorted(sources) if len(captures[j])]
    record=dict(views=sources)
    if len(sources)<4 or sources[-1]-sources[0]<4:
        return None,record
    observations=[]
    for rank,j in enumerate(sources):
        data=captures[j]
        p,q,za,zb=data[:,:2],data[:,2:4],data[:,4],data[:,5]
        origin=np.asarray(poses[j])
        xyz=(lift(p,za,k)-origin[:3,3])@origin[:3,:3]
        x,y=np.rint(q).astype(int).T
        cell=np.column_stack((x//3,y//3))
        fold=(x//7+2*(y//7))%4==0
        observations.append((xyz,lift(q,zb,k),p,q,za,zb,cell,fold,np.full(len(p),rank)))
    xyz,dest,p,q,za,zb,cell,fold,ranks=[np.concatenate(items) for items in zip(*observations,strict=True)]
    def unique_cells(mask):
        indices=np.flatnonzero(mask)
        if not len(indices):
            return indices
        first=np.unique(cell[indices],axis=0,return_index=True)[1]
        return indices[np.sort(first)]
    results=[]
    tests=[]
    record["tests"]=tests
    for arm in (0,1):
        train=(ranks%2==arm)&(fold==(arm==0))
        hold=(ranks%2!=arm)&(fold!=(arm==0))
        fit=unique_cells(train&(za>0))
        forward=unique_cells(hold&(za>0))
        reverse=unique_cells(hold&(zb>0))
        test=dict(train=len(fit),forward=len(forward),reverse=len(reverse))
        tests.append(test)
        if min(len(fit),len(forward),len(reverse))<6 or min(len(np.unique(ranks[ix])) for ix in (fit,forward,reverse))<2:
            return None,record
        pose=pose_fit(xyz[fit],q[fit],k)
        if pose is None:
            return None,record
        predicted,z=project(xyz[forward],pose,k)
        positive=(z>0)&(np.linalg.norm(predicted-q[forward],axis=1)<2.5)
        world=(dest[reverse]-pose[:3,3])@pose[:3,:3]
        backward=np.zeros(len(reverse),bool)
        for rank in np.unique(ranks[reverse]):
            take=ranks[reverse]==rank
            uv,z=project(world[take],np.asarray(poses[sources[rank]]),k)
            backward[take]=(z>0)&(np.linalg.norm(uv-p[reverse[take]],axis=1)<2.5)
        support=[float(positive.mean()),float(backward.mean())]
        test["support"]=support
        if min(support)<.8:
            return None,record
        results.append((min(support),pose,np.median(xyz[fit],axis=0)))
    a,b=results
    angle,dist=disagreement(a[1],b[1],(a[2]+b[2])/2)
    record.update(angle_deg=angle,center_m=dist)
    if angle>5 or dist>.010:
        return None,record
    return (a[1] if a[0]>=b[0] else b[1]).tolist(),record


def run(cache,work,mode,*,solver=solve,receipt="pooled-metric-grasped"):
    base=HERE/"expanded-source-grasped"
    previous=HERE/"reciprocal-guarded-grasped"
    ordinary=HERE/"continuity-grasped"
    prior=json.loads((base/"scores.json").read_bytes())["rows"]
    stored=cache/"reach-input-attribution"
    manifest={r["stream"]:r for r in json.loads((stored/"manifest.json").read_bytes())}
    catalog=catalog_inputs()
    gap=json.loads(gzip.decompress((previous/"gap-profile.json.gz").read_bytes()))
    native={r["stream"]:{s["frame"]:s for s in r["native_only"]} for r in gap["tracks"]}
    meshes={}
    rows=[]
    work.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    with tarfile.open(base/"decisions.tar.gz") as decisions,tarfile.open(ordinary/"grasped-trajectories.tar.gz") as roots,tarfile.open(previous/"grasped-trajectories.tar.gz") as primary:
        for r in prior:
            name=r["stream"]
            blobs=[a.extractfile(name).read() for a in (decisions,roots,primary)]
            frame_data,original,shipped=[json.loads(gzip.decompress(blob)) for blob in blobs]
            if [hashlib.sha256(blob).hexdigest() for blob in blobs]!=[r["sha256"],frame_data["ordinary_sha256"],frame_data["parent_sha256"]]:
                raise ValueError("different reference streams")
            subject,session,camera,filename=name.split("/")
            key=subject,session,camera,int(filename.split(".")[0])
            folder,spec=catalog[key]
            poses=list(shipped["poses"])
            for f in frame_data["frames"]:
                if f["all16"] is not None:
                    poses[f["frame"]]=f["all16"]["pose"]
            path=work/name
            if mode=="replay":
                changes=[]
                checks=[]
                if name in manifest:
                    cap=manifest[name]
                    data_path=stored/cap["file"]
                    if digest(data_path)!=cap["sha256"] or cap["archive_sha256"]!=shipped["archive_sha256"]:
                        raise ValueError("different sensor matches")
                    packet=next((cache/folder/"inputs").glob("*"+cap["archive_sha256"]+".zip"))
                    with ZipFile(packet) as z:
                        k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"],dtype=np.float64)
                    with np.load(data_path) as bundle:
                        for f in frame_data["frames"]:
                            i=f["frame"]
                            if poses[i] is not None:
                                continue
                            js=[e["source"] for e in f["edges"] if e["lag"]<=16]
                            data={j:bundle[f"{j}_{i}"] for j in js}
                            pose,report=solver(js,data,original["poses"],k)
                            checks.append(dict(frame=i,**report))
                            if pose is not None:
                                changes.append(i)
                                poses[i]=pose
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(gzip.compress(json.dumps(dict(poses=poses,changes=changes,checks=checks,
                                                source_sha256=r["sha256"]),allow_nan=False).encode(),mtime=0))
                continue
            trial=json.loads(gzip.decompress(path.read_bytes()))
            if trial["source_sha256"]!=r["sha256"] or trial["changes"]!=[i for i,(a,b) in enumerate(zip(poses,trial["poses"],strict=True)) if a!=b]:
                raise ValueError("different public proposals")
            truth,mesh=scoring_data(cache,folder,*key,len(poses),spec,meshes)
            if full_score(poses,truth,mesh)!=r["all16"]:
                raise ValueError("different reference scoring")
            summary=full_score(trial["poses"],truth,mesh)
            errs=dex_frames([polar_so3(p) for p in trial["poses"]],truth,mesh,summary) if trial["changes"] else {}
            rows.append(dict(stream=name,subject=subject,session=session,parent=r["all16"],trial=summary,native=r["native"],
                             sha256=digest(path),changed=[dict(frame=i,sdk=errs.get(i),native=native[name].get(i)) for i in trial["changes"]]))
    if mode=="score":
        if len(rows)!=48:
            raise ValueError("incomplete cohort")
        summary={arm:publication_comparison(((r["subject"],r["session"],r[arm],r["trial"]) for r in rows),
                                            {(r["subject"],r["session"]) for r in rows}) for arm in ("parent","native")}
        out=HERE/receipt
        out.mkdir(exist_ok=True)
        with tarfile.open(out/"trajectories.tar.gz","w:gz") as archive:
            for r in rows:
                archive.add(work/r["stream"],arcname=r["stream"])
        (out/"scores.json").write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("mode",choices=("replay","score"))
    run(**vars(p.parse_args()))
