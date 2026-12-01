"""Offline annotated-material bound for foreground coverage. Every arm here uses ground truth."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from prepare import render, triangles
from replay_dex_observations import decode
from score_dex_pair import MODELS
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison


def correspond(a,b,k,motion, *, require_color=True):
    rgb,mask,depth,ref=a
    target_rgb,target_mask,target_depth,target_ref=b
    y,x=np.nonzero(mask)
    if len(y)>16384:
        ix=np.linspace(0,len(y)-1,16384,dtype=int)
        y,x=y[ix],x[ix]
    origin=ref[y,x]
    valid=np.isfinite(origin)&(origin>.01)
    y,x,origin=y[valid],x[valid],origin[valid]
    points=(np.c_[x,y,np.ones(len(y))]@np.linalg.inv(k).T)*origin[:,None]
    predicted=points@motion[:3,:3].T+motion[:3,3]
    image=predicted@k.T
    q=image[:,:2]/np.maximum(image[:,2:],1.e-9)
    u,v=np.rint(q).astype(int).T
    height,width=mask.shape
    inside=(predicted[:,2]>.01)&(u>=0)&(v>=0)&(u<width)&(v<height)
    u,v=u.clip(0,width-1),v.clip(0,height-1)
    visible=inside&target_mask[v,u]&(abs(predicted[:,2]-target_ref[v,u])<=.002)
    photo=np.max(abs(rgb[y,x].astype(int)-target_rgb[v,u].astype(int)),axis=1)
    selected=np.flatnonzero(visible & (photo < 45) if require_color else visible)
    cells=y//3*((width+2)//3)+x//3
    order=selected[np.lexsort((photo[selected],cells[selected]))]
    kept=order[np.unique(cells[order],return_index=True)[1]]
    p=np.c_[x[kept],y[kept]].astype(np.float32)
    return p,q[kept],depth[y[kept],x[kept]],target_depth[v[kept],u[kept]],origin[kept]*1000,target_ref[v[kept],u[kept]]*1000,int(visible.sum())


def evaluate(cache,out):
    from measure_source_reach import choose
    from evidencescene.tracking._reciprocal_foreground_pose import disagreement, metric_motion
    parent=HERE/"continuity-grasped"
    sdk=HERE/"reciprocal-guarded-grasped"
    online=HERE/"expanded-source-grasped"
    roster=json.loads((online/"scores.json").read_bytes())["rows"]
    catalog=catalog_inputs()
    meshes={}
    rows=[]
    diagnostics=[]
    arms=("true_flow_sensor_depth","true_flow_rendered_depth")
    def read(stream,name,sha):
        blob=stream.extractfile(name).read()
        if hashlib.sha256(blob).hexdigest()!=sha:
            raise ValueError("different frozen source")
        return json.loads(gzip.decompress(blob))
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    with tarfile.open(parent/"grasped-trajectories.tar.gz") as roots,tarfile.open(sdk/"grasped-trajectories.tar.gz") as current,tarfile.open(online/"decisions.tar.gz") as frozen:
        for entry in roster:
            name=entry["stream"]
            registered=read(frozen,name,entry["sha256"])
            primary=read(roots,name,registered["ordinary_sha256"])
            base=read(current,name,registered["parent_sha256"])
            subject,session,camera,file=name.split("/")
            target=int(file.split(".")[0])
            key=subject,session,camera,target
            folder,spec=catalog[key]
            truth,mesh=scoring_data(cache,folder,*key,base["frames"],spec,meshes)
            paths={arm:list(base["poses"]) for arm in arms}
            frames=[]
            if registered["frames"]:
                packet=next((cache/folder/"inputs").glob("*"+base["archive_sha256"]+".zip"))
                if digest(packet)!=base["archive_sha256"]:
                    raise ValueError("wrong input")
                geometry=cache/"material-motion-audit/models"/MODELS[target-1]/"textured_simple.obj"
                vertices,faces=triangles(geometry)
                with ZipFile(packet) as z:
                    k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"],dtype=np.float64)
                    @lru_cache(maxsize=17)
                    def view(i):
                        stamp=f"{i:06d}"
                        rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB)
                        mask=decode(z,f"seg/{stamp}.png",-1)==target
                        depth=decode(z,f"depth/{stamp}.png",-1)
                        g=truth[i]
                        surface=render(vertices@g[:3,:3].T+g[:3,3],faces,k,*depth.shape) if g is not None else np.full(depth.shape,np.inf)
                        return rgb,mask,depth,surface
                    for f in registered["frames"]:
                        i=f["frame"]
                        sources=[e["source"] for e in f["edges"] if e["lag"]<=16]
                        reports=[]
                        proposals={arm:[] for arm in arms}
                        if truth[i] is not None and len(sources)>=2 and max(sources)-min(sources)>=4:
                            dest=view(i)
                            for j in sources:
                                if truth[j] is None:
                                    continue
                                motion=truth[i]@np.linalg.inv(truth[j])
                                p,q,az,bz,r1,r2,visible=correspond(view(j),dest,k,motion)
                                evidence=dict(source=j,matched=len(p),visible_pixels=visible)
                                for arm,za,zb in zip(arms,(az,r1),(bz,r2),strict=True):
                                    fit=metric_motion(k,p,q,za,zb)
                                    if fit is not None:
                                        transform,center,frac=fit
                                        pose=np.asarray(primary["poses"][j])
                                        deg,dist=disagreement(transform,motion,center)
                                        proposals[arm].append(dict(source=j,lag=i-j,pose=(transform@pose).tolist(),support=frac,
                                                                   center=np.linalg.solve(pose,np.r_[center,1])[:3].tolist()))
                                        evidence[arm]=dict(relative_angle_deg=deg,relative_center_error_mm=1000*dist)
                                reports.append(evidence)
                        decisions={}
                        for arm in arms:
                            decision=choose(proposals[arm],range(1,17))
                            decisions[arm]=decision
                            if decision:
                                paths[arm][i]=decision["pose"]
                        frames.append(dict(frame=i,edges=reports,decisions=decisions))
                diagnostics.append(dict(stream=name,mesh_sha256=digest(geometry),annotation_sha256=spec["action_sha256"],frames=frames))
            row=dict(stream=name,subject=subject,session=session,native=entry["native"],online16=entry["all16"])
            for arm in arms:
                metric=full_score(paths[arm],truth,mesh)
                errors=dex_frames([polar_so3(p) for p in paths[arm]],truth,mesh,metric) if frames else {}
                row[arm]=metric
                row[arm+"_added"]=[errors[f["frame"]] for f in frames if f["decisions"][arm] and f["frame"] in errors]
            rows.append(row)
    if len(rows)!=48 or len(diagnostics)!=7:
        raise ValueError("incomplete roster")
    summary={arm:publication_comparison(((r["subject"],r["session"],r["native"],r[arm]) for r in rows),
                                        {(r["subject"],r["session"]) for r in rows}) for arm in arms}
    out.mkdir(exist_ok=True)
    (out/"true-material-scores.json").write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False)+"\n")
    (out/"true-material-edges.json.gz").write_bytes(gzip.compress(json.dumps(diagnostics,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("out",type=Path)
    evaluate(**vars(p.parse_args()))
