"""Score all camera links and causal paths from the final primary object observation."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from local_links import observation_source
from measure_links import movement_error, reference


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def score(cache, primary, alternate, anchor, begin, end):
    a,b=read(primary),read(alternate)
    if any(a[k]!=b[k] for k in ("frames","scene","target")):
        raise ValueError("different replay cohorts")
    base={(r["source"],r["frame"]):r for r in a["links"]}
    new={(r["source"],r["frame"]):r for r in b["links"]}
    if set(new)!={ij for ij,r in base.items() if "current_from_source" not in r}:
        raise ValueError("incomplete fallback cohort")
    data,_,_,_=observation_source(cache,a["scene"],a["target"])
    ref=[reference(data/"truth"/a["scene"],i,a["target"]) for i in range(a["frames"])]
    results={}
    for mode in ("sift","either_direction","both_directions"):
        poses={anchor:(0.,np.eye(4),[])}
        errors=[]
        links={}
        for ij,r in sorted(base.items(),key=lambda x:(x[0][1],x[0][0])):
            j,i=ij
            if "current_from_source" in r:
                estimate=np.asarray(r["current_from_source"])
                support=r["validation"]["background_validation_inliers"]
                kind="sift"
            else:
                row=new[ij]
                if mode=="sift" or (mode=="both_directions" and not row.get("corroborated")):
                    continue
                fits=[(k,row[k]) for k in ("forward","reverse") if k in row]
                if not fits:
                    continue
                kind,info=max(fits,key=lambda v:v[1]["background_validation_inliers"])
                estimate=np.asarray(info["current_from_source"])
                support=info["background_validation_inliers"]
            links[j,i]=(estimate,support,kind)
            errors.append(dict(source=j,frame=i,kind=kind,**movement_error(estimate,ref[j],ref[i])))
            # Select higher-support paths without labels. The reference is never part of the path cost.
            if i<=anchor or j not in poses:
                continue
            cost=poses[j][0]+1/support
            if i not in poses or cost<poses[i][0]:
                poses[i]=cost,estimate@poses[j][1],poses[j][2]+[i]
        paths=[dict(frame=i,path=v[2],current_from_anchor=v[1].tolist(),
                    **movement_error(v[1],ref[anchor],ref[i])) for i,v in sorted(poses.items()) if begin<=i<=end]
        cycles=[]
        for (j,i),(direct,_,_) in links.items():
            for k in range(j+1,i):
                if (j,k) in links and (k,i) in links:
                    composed=links[k,i][0]@links[j,k][0]
                    delta=movement_error(composed,ref[j],direct@ref[j])
                    cycles.append(dict(source=j,via=k,frame=i,**delta))
        results[mode]=dict(links=errors,cycles=cycles,paths=paths)
    return dict(anchor=anchor,gap=[begin,end],scene=a["scene"],target=a["target"],modes=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","primary","alternate"):
        p.add_argument(key,type=Path)
    p.add_argument("--anchor",type=int,required=True)
    p.add_argument("--begin",type=int,required=True)
    p.add_argument("--end",type=int,required=True)
    print(json.dumps(score(**vars(p.parse_args())),allow_nan=False))
