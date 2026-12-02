"""Metric camera links from measured exterior points and GPU forward-backward image flow."""

import argparse
from collections import deque
import gzip
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from local_links import observation_source, load_frame
from evidencescene.tracking._context_rgbd_flow import load_model, WEIGHTS_SHA256
from evidencescene.tracking._multiview_registration import lift, transform


class Image:
    def __init__(self, frame):
        self.k = frame.intrinsics
        self.gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        self.depth = frame.depth_mm
        mask = np.asarray(frame.mask > 0, np.uint8)
        self.exterior = cv2.dilate(mask, np.ones((9,9), np.uint8)) == 0
        score = cv2.cornerMinEigenVal(self.gray, 5)
        valid = self.exterior & (self.depth > 0) & (score > 1e-5)
        y,x = np.nonzero(valid)
        cells = (y//16)*((mask.shape[1]+15)//16)+x//16
        rank = np.lexsort((-score[y,x],cells))
        first = np.unique(cells[rank],return_index=True)[1]
        take = rank[first]
        self.pixels = np.column_stack((x[take],y[take])).astype(np.float32)
        self.xyz = lift(self.pixels, self.depth[y[take],x[take]]*.001, self.k)
        h,w = mask.shape
        grid = tuple(max(8,round(v*384/max(w,h)/8)*8) for v in (w,h))
        self.scale = np.array(grid,dtype=np.float32)/[w,h]
        self.image = cv2.resize(frame.color_rgb, grid, interpolation=cv2.INTER_AREA)


def dense_pair(left,right,model):
    rgb = torch.from_numpy(np.stack((left.image,right.image))).to("cuda").permute(0,3,1,2).contiguous().float()/127.5-1
    with torch.inference_mode():
        return model(rgb,rgb.flip(0),num_flow_updates=12)[-1].permute(0,2,3,1).cpu().numpy()


def sample(field, uv):
    # cv2.remap supports at most 32767 rows, and the grid here has at most one point per exterior cell.
    mapping = uv.astype(np.float32)
    return cv2.remap(field,mapping[:,0:1],mapping[:,1:2],cv2.INTER_LINEAR)[:,0]


def fit(source,destination,forward,backward):
    p = source.pixels
    if len(p) < 24:
        return None
    scaled = (p+.5)*source.scale-.5
    next_scaled = scaled+sample(forward,scaled)
    closure = next_scaled+sample(backward,next_scaled)-scaled
    guess = ((next_scaled+.5)/destination.scale-.5).astype(np.float32)
    opts = dict(winSize=(15,15),maxLevel=1,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(source.gray,destination.gray,p,guess.copy(),**opts)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(destination.gray,source.gray,q,p.copy(),**opts)
    x,y = np.rint(q).astype(int).T
    h,w = destination.gray.shape
    take = (x>=0)&(x<w)&(y>=0)&(y<h)
    x,y = x.clip(0,w-1),y.clip(0,h-1)
    take &= destination.exterior[y,x] & (ok.ravel()>0) & (rev.ravel()>0)
    take &= (np.linalg.norm(closure,axis=1)<1.25)&(np.linalg.norm(back-p,axis=1)<1.2)&(np.linalg.norm(q-guess,axis=1)<4)
    cells = np.floor(p[take]/32).astype(int)
    held = (cells[:,0]+2*cells[:,1])%4==0
    obj,uv=source.xyz[take],q[take]
    if (~held).sum()<15 or len(np.unique(cells[held],axis=0))<5:
        return None
    ok,r,t,inliers=cv2.solvePnPRansac(obj[~held],uv[~held],destination.k,None,iterationsCount=160,
                                      reprojectionError=2.,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<12:
        return None
    indices=np.flatnonzero(~held)[inliers.ravel()]
    r,t=cv2.solvePnPRefineLM(obj[indices],uv[indices],destination.k,None,r,t)
    matrix=np.eye(4)
    matrix[:3,:3],matrix[:3,3]=cv2.Rodrigues(r)[0],t.ravel()
    xyz=transform(obj[held],matrix)
    proj=xyz@destination.k.T
    residual=np.linalg.norm(proj[:,:2]/np.maximum(proj[:,2:],.01)-uv[held],axis=1)
    valid=(xyz[:,2]>0)&(residual<2)
    if valid.mean()<.7 or len(np.unique(cells[held][valid],axis=0))<5:
        return None
    observed=destination.depth[y[take][held],x[take][held]]*.001
    known=valid & (observed>0)
    if known.sum()>=6 and np.median(abs(xyz[known,2]-observed[known]))>.015:
        return None
    return matrix,dict(fit_inliers=len(indices),background_validation_inliers=int(valid.sum()),
                       validation_regions=len(np.unique(cells[held][valid],axis=0)),
                       measured_validation_ranges=int(known.sum()),median_validation_px=float(np.median(residual)))


def run(cache, source, model):
    original=json.loads(gzip.decompress(source.read_bytes()))
    _, folder,k,ix=observation_source(cache,original["scene"],original["target"])
    anchors=deque(maxlen=8)
    links={(row["source"],row["frame"]):row for row in original["links"]}
    results=[]
    for i in range(original["frames"]):
        raw=load_frame(folder,i,ix,k)
        now=Image(raw)
        for j,earlier,digest in anchors:
            if (j,i) not in links:
                continue
            base=links[j,i]
            if (digest,raw.evidence_hash)!=(base["source_hash"],base["target_hash"]):
                raise ValueError("changed camera observations")
            if "current_from_source" in base:
                continue
            flows=dense_pair(earlier,now,model)
            forward=fit(earlier,now,flows[0],flows[1])
            reverse=fit(now,earlier,flows[1],flows[0])
            row=dict(source=j,frame=i,source_hash=digest,target_hash=raw.evidence_hash)
            for label,proposal in (("forward",forward),("reverse",reverse)):
                if proposal is not None:
                    m,info=proposal
                    row[label]=dict(current_from_source=(m if label=="forward" else np.linalg.inv(m)).tolist(),**info)
            if forward is not None and reverse is not None:
                a,b=forward[0],np.linalg.inv(reverse[0])
                shift=float(np.median(np.linalg.norm(transform(earlier.xyz,a)-transform(earlier.xyz,b),axis=1)))
                angle=float(np.rad2deg(np.arccos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))))
                row.update(disagreement_m=shift,disagreement_deg=angle,corroborated=shift<.015 and angle<5.)
            results.append(row)
        anchors.append((i,now,raw.evidence_hash))
    return dict(scene=original["scene"],target=original["target"],frames=original["frames"],links=results,
                weights_sha256=WEIGHTS_SHA256)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","original","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    model=load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    result=run(a.cache,a.original,model)
    a.output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
