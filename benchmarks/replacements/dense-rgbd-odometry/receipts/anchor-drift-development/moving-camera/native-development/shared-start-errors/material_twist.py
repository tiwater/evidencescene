"""Discriminate one-axis pose hypotheses from causally tracked material point identities."""
import argparse
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import causal_grasp_queries as queries
from choose_measured_twist import ANGLES, twists
from score_metric_challenges import HERE


def reproject(points, motions, k):
    xyz=motions[:,:3,:3] @ points.T + motions[:,:3,3,None]
    xy=k @ xyz
    return (xy[:,:2]/np.maximum(1e-9,xy[:,2:])).transpose(0,2,1),xyz[:,2]


def support(k,relative,matches):
    p,q,sd,td=matches
    x,y=np.rint(p).astype(int).T
    fold=(x//7+2*(y//7))%4==0
    rows=[]
    for src,dst,depth,motions in ((p,q,sd,relative),(q,p,td,np.linalg.inv(relative))):
        measured=depth>0
        if min((measured&fold).sum(),(measured&~fold).sum())<6:
            return None
        xyz=(np.c_[src,np.ones(len(src))] @ np.linalg.inv(k).T)*(.001*depth[:,None])
        pixel,z=reproject(xyz,motions,k)
        hits=(z>0)&(np.linalg.norm(pixel-dst[None],axis=2)<2.5)
        rows.extend(hits[:,part&measured].mean(axis=1) for part in (fold,~fold))
    return np.asarray(rows)


def strongest(scores):
    angles=ANGLES[scores.argmax(axis=1)]
    counts=scores.min(axis=0)
    index=int(np.argmax(counts))
    candidate=ANGLES[index]
    delta=abs((ANGLES-candidate+180)%360-180)
    if index==0 or np.max(abs((angles-candidate+180)%360-180))>10:
        return None
    best=scores[:,index]
    rivals=np.maximum(scores[:,0],scores[:,delta>=30].max(1))
    return index if min(best)>=.8 and min(best-rivals)>=.15 else None


original_observer=queries.observe


def observer(packet,raw,model):
    sensor=observer.axes[raw["archive_sha256"],raw["target"]]
    record=[dict(frame=i,edges=[]) for i in range(raw["frames"])]
    if not sensor["accepted"]:
        return record
    from zipfile import ZipFile
    with ZipFile(packet) as data:
        k=np.asarray(json.loads(data.read("camera.json"))["intrinsics"],dtype=float)
    rotations=twists(np.asarray(raw["poses"][0]),sensor["models"][0])
    bank_times={}
    scores={}
    original_follow=queries.Bank.follow

    def follow(bank,*args):
        matches=original_follow(bank,*args)
        i=bank_times.get(bank.index,bank.index)+1
        bank_times[bank.index]=i
        ordinary=raw["poses"][i]
        if i<=8 or ordinary is None or not bank.certified:
            return matches
        moves=np.asarray(ordinary)@rotations@np.linalg.inv(bank.source_pose)
        s=support(k,moves,matches)
        if s is not None:
            scores.setdefault(i,{})[bank.index]=s
        return matches

    with patch.object(queries.Bank,"follow",follow):
        base=original_observer(packet,raw,model)
    for i,row in enumerate(base):
        row.pop("choice",None)
        row.pop("angle_deg",None)
        row.pop("distance_m",None)
        subset=scores.get(i,{})
        if subset:
            row["angular_support"]={str(j):s.tolist() for j,s in subset.items()}
        if len(subset)==2:
            best=strongest(np.concatenate([subset[0],subset[8]]))
            if best is not None:
                row.update(angle_deg=int(ANGLES[best]),choice=(raw["poses"][i]@rotations[best]).tolist())
    return base


def run(cache,work,action):
    base=HERE.parents[2]/"reciprocal-fresh/reachable-sdk"
    import tarfile
    sources=json.loads((HERE/"measured-first-axis/public.json").read_bytes())
    axes={}
    from hashlib import sha256
    with tarfile.open(base/"trajectories.tar.gz") as arc:
        for s in sources:
            blob=arc.extractfile("trial/opened/"+s["stream"]).read()
            if sha256(blob).hexdigest()!=s["trajectory_sha256"]:
                raise ValueError("different measured axis")
            raw=json.loads(gzip.decompress(blob))
            axes[raw["archive_sha256"],raw["target"]]=s["sensor"]
    observer.axes=axes
    # Share the exact causal queries, input checks, and independent scorer, with separate output paths.
    with patch.object(queries,"observe",observer):
        queries.run(cache,work,action,48,output_root=HERE/"material-twist")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("action",choices=["observe","score"])
    run(**vars(parser.parse_args()))
