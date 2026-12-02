"""Quantify ungated hold-last errors and why the shipped static observation verifier abstained."""
import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import sys

import cv2
import numpy as np

from evidencescene.tracking._visible_surface import observations, stable_background_regions, verify
from run import HERE, output_name
sys.path.insert(0,str(HERE.parent/"moving-camera/native-development/shared-start-errors"))
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from score_transfer import full_score
from cache_dex_s0 import digest
from replay_dex_observations import decode


def stage(anchor, current):
    a, b = anchor.mask, current.mask
    ad, bd = anchor.depth_mm, current.depth_mm
    visible = a & b & (ad>0) & (bd>0)
    y, x = np.nonzero(visible)
    if len(x)<24:
        return "overlap"
    dz=abs(ad[y,x].astype(float)-bd[y,x])
    rgb=abs(anchor.color_rgb[y,x].astype(float)-current.color_rgb[y,x]).max(axis=1)
    good=(dz<8)&(rgb<26)
    if good.mean()<.72 or len(np.unique(np.c_[y[good]//5,x[good]//5],axis=0))<5:
        return "appearance_and_range"
    for vanished, old, new in ((a&~b,ad,bd),(b&~a,bd,ad)):
        valid=vanished&(old>0)&(new>0)
        if np.sum(new[valid].astype(float)>old[valid].astype(float)+12)>.10*min(a.sum(),b.sum()):
            return "free_space"
    if stable_background_regions(anchor,current,a,b)<8:
        return "background"
    if observations(anchor,current) is None:
        raise ValueError("diagnostic diverged from SDK")
    return "verified" if verify(anchor,current) is not None else "surface_discrimination"


def run(work):
    roster=json.loads((HERE/"roster.json").read_bytes())
    coverage={r["stream"]:r for r in json.loads(gzip.decompress((HERE/"coverage.json.gz").read_bytes()))["rows"]}
    meshes={}
    rows=[]
    public={r["stream"]:r for r in json.loads(gzip.decompress((HERE/"coverage-observations.json.gz").read_bytes()))}
    for spec in roster["targets"]:
        name=output_name(spec)
        assessment=coverage[str(name)]
        path=work/"trajectories/889d891"/name
        original=json.loads(gzip.decompress(path.read_bytes()))
        if digest(path)!=public[str(name)]["trajectory_sha256"]:
            raise ValueError("different baseline trajectory")
        poses=list(original["poses"])
        cases={}
        if poses[0] is not None and assessment["missing"]:
            packet=work/"inputs"/spec["filename"]
            if digest(packet)!=original["archive_sha256"]:
                raise ValueError("different public inputs")
            with ZipFile(packet) as z:
                k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"])
                for i,p in enumerate(original["poses"]):
                    stamp=f"{i:06d}"
                    frame=SimpleNamespace(mask=decode(z,f"seg/{stamp}.png",-1)==spec["target"],
                                          depth_mm=decode(z,f"depth/{stamp}.png",-1),intrinsics=k,
                                          color_rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB))
                    if i==0:
                        initial=frame
                    if p is not None:
                        last_index,last=i,frame
                    else:
                        cases[i]=dict(last=last_index,initial_stage=stage(initial,frame),last_stage=stage(last,frame))
                        poses[i]=original["poses"][last_index]
        truth,mesh=scoring_data(work.parent,work.name,spec["subject"],spec["session"],spec["camera"],spec["target"],len(poses),spec,meshes)
        scores=full_score(poses,truth,mesh)
        if cases:
            errors=dex_frames([polar_so3(p) for p in poses],truth,mesh,scores)
            for i,record in cases.items():
                record["score"]=errors.get(i)
        rows.append(dict(stream=str(name),observations=len(poses),counterfactual=scores,holds=cases))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    print(json.dumps(run(parser.parse_args().work), allow_nan=False))
