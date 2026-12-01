"""Measure immutable-reference support for zero camera motion using distributed RGB-D background rays."""
import argparse
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"first-metric-link"))
from check_alignment import observation_source
from measure_links import load_frame
sys.path.insert(0,str(HERE.parents[7]/"benchmarks/competitors/2026-11-21-public-suite"))
from suite_common import default_paths, open_laval_observations


class Features:
    def __init__(self,rgb,depth,mask):
        self.gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        self.depth=depth
        self.keep=cv2.dilate((mask>0).astype(np.uint8), np.ones((9,9),np.uint8))==0
        h,w=depth.shape
        # A fixed grid caps work on large images, and keeps separate image regions represented.
        self.uv=cv2.goodFeaturesToTrack(self.gray,144,.015,max(5,min(w,h)//30),
                                        mask=np.uint8(self.keep&(depth>0)),blockSize=5)
        if self.uv is not None:
            self.uv=self.uv.reshape(-1,2)

    def check(self,other):
        if self.uv is None or len(self.uv)<24:
            return dict(passes=False,reason="insufficient_features")
        p=self.uv
        q,fw,_=cv2.calcOpticalFlowPyrLK(self.gray,other.gray,p,None,winSize=(15,15),maxLevel=2)
        back,rv,_=cv2.calcOpticalFlowPyrLK(other.gray,self.gray,q,None,winSize=(15,15),maxLevel=2)
        x,y=p.astype(int).T
        h,w=self.gray.shape
        dest_x,dest_y=np.rint(q).astype(int).T
        valid=(dest_x>=0)&(dest_x<w)&(dest_y>=0)&(dest_y<h)
        dest_x,dest_y=dest_x.clip(0,w-1),dest_y.clip(0,h-1)
        delta=np.linalg.norm(q-p,axis=1)
        z=other.depth[dest_y,dest_x]
        good=(valid&other.keep[dest_y,dest_x]&(fw.ravel()>0)&(rv.ravel()>0)
              &(np.linalg.norm(back-p,axis=1)<.5)&(delta<.4)&(z>0)&(abs(self.depth[y,x].astype(int)-z)<12))
        tiles=(y*6//h)*8+(x*8//w)
        fold=(y*6//h+x*8//w)%2
        folds=[]
        for value in (0,1):
            take=fold==value
            votes=take&good
            total=int(take.sum())
            folds.append(dict(features=total,passing=int(votes.sum()),tiles=len(set(tiles[votes].tolist())),
                              fraction=float(votes.sum()/total) if total else 0.))
        return dict(passes=all(f["fraction"]>=.7 and f["tiles"]>=5 and f["passing"]>=12 for f in folds),
                    folds=folds)


def probe(frames):
    rows=[]
    initial=previous=None
    for index,(rgb,dep,mask) in enumerate(frames):
        start=perf_counter()
        current=Features(rgb,dep,mask)
        if initial is None:
            initial=previous=current
            continue
        if index==1:
            result=previous.check(current)
            row=dict(initial=result,previous=result)
        else:
            row=dict(initial=initial.check(current),previous=previous.check(current))
        row.update(frame=index,elapsed_ms=(perf_counter()-start)*1000)
        rows.append(row)
        previous=current
    return dict(frames=len(rows)+1,first_accepted=sum(r["initial"]["passes"] for r in rows),
                previous_accepted=sum(r["previous"]["passes"] for r in rows),
                median_ms=float(np.median([r["elapsed_ms"] for r in rows])),rows=rows)


def run(cache):
    result={}
    for name in ("clock-hard","clock-full","cookiejar"):
        stream,_=open_laval_observations(default_paths()["laval_root"]/name)
        result[name]=probe((f["rgb"],f["depth_mm"],f["mask"]) for f in (stream[i] for i in range(len(stream))))
    for scene,target in (("004_007_024_037_040_052","025_mug"),("004_005_008_025_037","037_scissors")):
        _,folder,k,label=observation_source(cache,scene,target)
        count=len(list(folder.glob("*.seg.png")))
        observations=(load_frame(folder,i,label,k) for i in range(count))
        result[scene]=probe((f.color_rgb,f.depth_mm,f.mask) for f in observations)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    args.output.write_bytes(gzip.compress(json.dumps(run(args.cache),allow_nan=False).encode(),mtime=0))
