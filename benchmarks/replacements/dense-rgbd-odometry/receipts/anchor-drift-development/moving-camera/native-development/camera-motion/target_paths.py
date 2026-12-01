"""Validate proposed camera paths on directly observed target motion before pose scoring."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from local_links import observation_source, load_frame
from evidencescene.tracking._context_rgbd_flow import load_model, WEIGHTS_SHA256
from evidencescene.tracking._scene_supported_reentry import corroborate
from evidencescene.tracking._temporal_bearing_recovery import TargetView, tracked_points


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def paths(original, additional, anchor):
    extra={(r["source"],r["frame"]):r for r in additional["links"]}
    table={anchor:(0.,np.eye(4),[])}
    for r in sorted(original["links"],key=lambda row:(row["frame"],row["source"])):
        j,i=r["source"],r["frame"]
        if j not in table or i<=anchor:
            continue
        if "current_from_source" in r:
            m,n=np.asarray(r["current_from_source"]),r["validation"]["background_validation_inliers"]
        else:
            row=extra[j,i]
            if any(row[k]!=r[k] for k in ("source_hash","target_hash")):
                raise ValueError("unpaired edge")
            fits=[row[k] for k in ("forward","reverse") if k in row]
            if not fits:
                continue
            best=max(fits,key=lambda fit:fit["background_validation_inliers"])
            m,n=np.asarray(best["current_from_source"]),best["background_validation_inliers"]
        cost=table[j][0]+1/n
        if i not in table or cost<table[i][0]:
            table[i]=cost,m@table[j][1],table[j][2]+[i]
    return table


def native_seeds(frame, view):
    # Sample original sensor pixels first. Keep the strongest corner per 8-pixel flow cell.
    inside=cv2.erode(frame.mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
    y,x=np.nonzero(inside&(frame.depth_mm>0))
    uv=np.column_stack((x,y))
    crop=(uv*view.scale+view.origin).astype(np.float32)
    u,v=np.rint(crop).astype(int).T
    valid=(u>=0)&(u<192)&(v>=0)&(v<192)
    u,v,x,y,crop=(a[valid] for a in (u,v,x,y,crop))
    interior=cv2.erode(view.mask,np.ones((3,3),np.uint8))>0
    valid=interior[v,u]
    u,v,x,y,crop=(a[valid] for a in (u,v,x,y,crop))
    strength=cv2.cornerMinEigenVal(cv2.cvtColor(view.image,cv2.COLOR_RGB2GRAY),5)[v,u]
    cells=(v//8)*24+u//8
    order=np.lexsort((-strength,cells))
    ids=order[np.unique(cells[order],return_index=True)[1]]
    return crop[ids],np.column_stack((x[ids],y[ids],frame.depth_mm[y[ids],x[ids]]))


def run(cache, folder, raw, attempts, output):
    original,additional=read(folder/"local-links.json.gz"),read(folder/"local-flow.json.gz")
    scene,name=original["scene"],original["target"]
    parent=read(raw)
    if (parent["scene"],parent["object"],parent["frames"])!=(scene,name,original["frames"]):
        raise ValueError("invalid parent receipt")
    _,images,k,label=observation_source(cache,scene,name)
    matches=read(attempts)
    sources={}
    for row in matches:
        j=row["source"]
        if j in sources:
            continue
        if parent["poses"][j] != row["source_pose"]:
            raise ValueError("retained source pose was not published in the ordinary stream")
        frame=load_frame(images,j,label,k)
        view=TargetView.read(frame,j,None)
        seeds,ranges=native_seeds(frame,view)
        sources[j]=(view,seeds,ranges,paths(original,additional,j),np.asarray(row["source_pose"]))
    model=load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    rows=[]
    predictions=list(parent["poses"])
    for i in sorted({r["frame"] for r in matches}):
        if parent["poses"][i] is not None:
            raise ValueError("expected an original abstention")
        frame=load_frame(images,i,label,k)
        view=TargetView.read(frame,i,None)
        row=dict(frame=i,attempts=[])
        best=None
        for j in sorted({r["source"] for r in matches if r["frame"]==i}):
            earlier,seeds,ranges,table,pose=sources[j]
            if i not in table or view is None or len(seeds)<18:
                continue
            _,relative,route=table[i]
            dst,valid=tracked_points(earlier,view,seeds,model)
            obs=view.sample(dst[valid])
            h,w=frame.mask.shape
            x,y=np.rint(obs[:,:2]).astype(int).T
            inside=(x>=0)&(x<w)&(y>=0)&(y<h)
            inside &= frame.mask[y.clip(0,h-1),x.clip(0,w-1)]>0
            evidence=corroborate(ranges[valid][inside],seeds[valid][inside],obs[inside,:2],
                                 k,relative,obs[inside,2])
            record=dict(source=j,path=route,verified_flow=int(inside.sum()),seeds=len(seeds),evidence=evidence)
            row["attempts"].append(record)
            if evidence and (best is None or evidence["checked_cells"]>best[0]):
                best=evidence["checked_cells"],j,relative@pose
        if best is not None:
            _,row["selected"],accepted=best
            predictions[i]=accepted.tolist()
        rows.append(row)
    payload=dict(scene=scene,object=name,flow_weights_sha256=WEIGHTS_SHA256,poses=predictions,rows=rows,
                 decoded_inputs_sha256=parent["decoded_inputs_sha256"],parent_pose_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
    output.write_bytes(gzip.compress(json.dumps(payload,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","folder","raw","attempts","output"):
        p.add_argument(name,type=Path)
    cv2.setRNGSeed(0)
    cv2.setNumThreads(1)
    run(**vars(p.parse_args()))
