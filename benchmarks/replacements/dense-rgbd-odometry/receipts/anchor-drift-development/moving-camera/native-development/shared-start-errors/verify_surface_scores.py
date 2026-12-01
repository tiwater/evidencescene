"""Recompute both witnesses' projections, alternative poses and primary rival using CPU sensor arrays."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"first-metric-link"))
from check_alignment import observation_source
from measure_links import load_frame
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput


def directions(source, dest, poses, fold):
    samples=source.samples[fold]
    p=poses.astype(np.float32)
    xyz=samples[:,:3] @ p[:,:3,:3].transpose(0,2,1) + p[:,None,:3,3]
    x,y,z=xyz.transpose(2,0,1)
    k=dest.intrinsics
    u=np.rint(k[0,0]*x/z+k[0,2]).astype(int)
    v=np.rint(k[1,1]*y/z+k[1,2]).astype(int)
    h,w=dest.depth.shape
    valid=(z>0)&(u>=0)&(v>=0)&(u<w)&(v<h)
    u,v=u.clip(0,w-1),v.clip(0,h-1)
    low=dest.low[v,u]
    valid &= low>0
    free=np.where(valid,np.clip((low*np.float32(.001)-z-.008)/.015,0,4),0)
    contact=valid & (dest.mask[v,u]>0) & (abs(dest.depth[v,u]*np.float32(.001)-z)<.012)
    rgb_delta=np.max(abs(dest.color[v,u].astype(np.float32)-samples[None,:,3:]),axis=-1)
    return np.stack((free,contact,contact&(rgb_delta<35)),axis=-1).mean(axis=1,dtype=np.float32)


def alternatives(surface):
    points=surface.samples[0][:,:3]
    center=np.median(points,axis=0)
    axes=np.linalg.svd(points-center,full_matrices=False)[2]
    poses=[np.eye(4)]
    for axis in axes:
        for deg in (-90,-30,30,90,180):
            m=np.eye(4)
            m[:3,:3]=Rotation.from_rotvec(axis*np.deg2rad(deg)).as_matrix()
            m[:3,3]=center-m[:3,:3]@center
            poses.append(m)
        for shift in (-.015,.015):
            m=np.eye(4)
            m[:3,3]=shift*axis
            poses.append(m)
    return np.array(poses)


def verify(cache, folder):
    registered=json.loads(gzip.decompress((folder/"trial.json.gz").read_bytes()))
    trace=json.loads(gzip.decompress((folder/"camera-paths.json.gz").read_bytes()))
    _, inputs,k,mask=observation_source(cache,registered["scene"],registered["object"])
    # This revision uses the SciPy/OpenCV sensor query. Select host arrays for
    # the array-conversion operations so the verifier performs no GPU kernels.
    repo=HERE.parents[7]
    rel="evidencescene/tracking/_sparse_measured_surface.py"
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"cpu_ranges.py"
        path.write_bytes(subprocess.check_output(["git","-C",str(repo),"show","27ad8b9:"+rel]))
        spec=importlib.util.spec_from_file_location("evidencescene.tracking.cpu_ranges",path)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.cp=np
    @lru_cache(maxsize=10)
    def surface(index,hash_value):
        image=load_frame(inputs,index,mask,k)
        h=hashlib.sha256()
        for part in (image.color_rgb,image.depth_mm,image.mask):
            h.update(part)
        stamp=1_000_000_000+index*33_333_333
        packet=RegisteredBundleTrackInput(("ycbm",0,"r200",registered["scene"],"color","rgbd",registered["object"]),
                                          stamp,stamp,image.color_rgb,image.depth_mm,image.mask,k,h.hexdigest())
        if packet.evidence_hash!=hash_value:
            raise ValueError("different sensor frame")
        return mod.SparseSurface(packet)
    paths={}
    edges={}
    reports=[]
    for row in trace:
        i=row["frame"]
        if row["primary"] is not None:
            paths[row["input"]]=np.eye(4)
        evidence=row["evidence"] or {}
        for e in evidence.get("edges",[]):
            edges[e["edge_sha256"]]=np.array(e["current_from_source"])
        for record in evidence.get("paths",[]):
            paths[record["path_sha256"]]=edges[record["edge_sha256"]]@paths[record["parent_path_sha256"]]
        link=row["accepted"]
        if not link or link["method"]!="primary_challenged_by_two_measured_surfaces":
            continue
        current=surface(i,row["input"])
        for witness in link["witnesses"]:
            j=witness["source_frame_index"]
            anchor=surface(j,witness["source_hash"])
            ordinary=np.asarray(row["primary"])@np.linalg.inv(registered["poses"][j])
            motion=paths[witness["path_sha256"]]
            poses=np.concatenate((motion@alternatives(anchor),ordinary[None]))
            for fold,key in enumerate(("fit","validation")):
                f,c,rgb=(directions(anchor,current,poses,fold)+
                         directions(current,anchor,np.linalg.inv(poses),fold)).T
                scores=.3*c+.7*rgb-.4*f
                score=float(scores[0])
                margin=score-float(scores[1:].max())
                original=witness[key]
                reports.append(dict(frame=i,source=j,fold=key,score=score,margin=margin,
                                    margin_over_primary=score-float(scores[-1]),
                                    score_difference=score-original["score"],margin_difference=margin-original["rival_margin"],
                                    passes=bool(score>.5 and margin>.06)))
    if not reports:
        raise ValueError("no primary pose challenges")
    return dict(frames=len({r["frame"] for r in reports}),witness_folds=len(reports),
                independently_passed=sum(r["passes"] for r in reports),
                largest_score_difference=max(abs(r["score_difference"]) for r in reports),
                largest_margin_difference=max(abs(r["margin_difference"]) for r in reports),rows=reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("folder",type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())),indent=2,allow_nan=False))
