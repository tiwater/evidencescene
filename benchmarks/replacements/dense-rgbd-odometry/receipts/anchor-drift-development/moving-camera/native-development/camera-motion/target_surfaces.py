"""Verify local camera links against measured object surfaces and explicit rival motions."""

import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from local_links import observation_source, load_frame
from target_paths import read, paths
from evidencescene.tracking._observed_surface_comparison import Surface, direction


def rivals(surface):
    xyz=surface.samples[0][:,:3].get()
    center=np.median(xyz,axis=0)
    _,_,axes=np.linalg.svd(xyz-center,full_matrices=False)
    transforms=[np.eye(4)]
    for axis in axes:
        for angle in (-90,-30,30,90,180):
            r=Rotation.from_rotvec(np.deg2rad(angle)*axis).as_matrix()
            t=np.eye(4)
            t[:3,:3],t[:3,3]=r,center-r@center
            transforms.append(t)
        for scale in (-.015,.015):
            t=np.eye(4)
            t[:3,3]=scale*axis
            transforms.append(t)
    return np.array(transforms)


def corroborate(source,target,motion,alternatives):
    motions=motion@alternatives
    inverse=np.linalg.inv(motions)
    result={}
    for name,held in (("fit",False),("validation",True)):
        _,conflict,support,color=(direction(source,target,motions,held)+direction(target,source,inverse,held)).T
        scores=.3*support+.7*color-.4*conflict
        result[name]=dict(score=float(scores[0]), margin=float(scores[0]-scores[1:].max()))
        if scores[0]<=.5 or result[name]["margin"]<=.06:
            return False,result
    return True,result


def run(cache, folder, raw, output, sparse=False, long_anchors=False):
    original,extra=read(folder/"local-links.json.gz"),read(folder/"local-flow.json.gz")
    surface_type=Surface
    if sparse:
        from sparse_surface import SparseSurface
        surface_type=SparseSurface
    parent=read(raw)
    scene,name=original["scene"],original["target"]
    _,images,k,label=observation_source(cache,scene,name)
    alternate={(r["source"],r["frame"]):r for r in extra["links"]}
    sources=deque(maxlen=8)
    historical=deque(maxlen=8)
    candidates={}
    for r in original["links"]:
        j,i=r["source"],r["frame"]
        if "current_from_source" in r:
            candidates[j,i]=r["current_from_source"],r["validation"]["background_validation_inliers"]
        else:
            opposite=alternate[j,i]
            fits=[opposite[key] for key in ("forward","reverse") if key in opposite]
            if fits:
                top=max(fits,key=lambda f:f["background_validation_inliers"])
                candidates[j,i]=top["current_from_source"],top["background_validation_inliers"]
    output_poses=[]
    log=[]
    for i,parent_pose in enumerate(parent["poses"]):
        raw_frame=load_frame(images,i,label,k)
        surface=surface_type(raw_frame)
        row=dict(frame=i, surface_ready=bool(surface.ready), comparisons=[])
        if parent_pose is not None:
            selected=np.asarray(parent_pose)
            route, cost=[i],0.
        else:
            selected, route, cost=None, [], float("inf")
            for j,earlier,alternatives,prior,path,prior_cost in sources:
                if prior is None or (j,i) not in candidates or not (earlier.ready and surface.ready):
                    continue
                motion, support=candidates[j,i]
                motion=np.asarray(motion)
                accepted,evidence=corroborate(earlier,surface,motion,alternatives)
                row["comparisons"].append(dict(source=j,accepted=accepted,**evidence))
                if accepted and prior_cost+1/support<cost:
                    cost=prior_cost+1/support
                    selected=motion@prior
                    route=path+[i]
            if selected is not None:
                row["route"]=route
        if selected is None and long_anchors and surface.ready:
            for j,earlier,alternatives,anchor_pose,table in reversed(historical):
                if i not in table:
                    continue
                route_cost,motion,edges=table[i]
                accepted,evidence=corroborate(earlier,surface,motion,alternatives)
                row["comparisons"].append(dict(source=j,accepted=accepted,through_camera_path=True,**evidence))
                if accepted and route_cost<cost:
                    cost=route_cost
                    selected=motion@anchor_pose
                    route=[j,i]
                    row["route"]=route
                    row["camera_edges"]=edges
        if parent_pose is not None and long_anchors and surface.ready and i%8==0:
            historical.append((i,surface,rivals(surface),selected,paths(original,extra,i)))
        output_poses.append(None if selected is None else selected.tolist())
        log.append(row)
        sources.append((i,surface,rivals(surface) if surface.ready else None,selected,route,cost))
    if len(log)!=original["frames"] or (parent["scene"],parent["object"])!=(scene,name):
        raise ValueError("unexpected observation sequence")
    result=dict(scene=scene,object=name,decoded_inputs_sha256=parent["decoded_inputs_sha256"],poses=output_poses,
                parent_pose_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),rows=log)
    output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","folder","raw","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--sparse",action="store_true")
    p.add_argument("--long-anchors",action="store_true")
    cv2.setNumThreads(1)
    run(**vars(p.parse_args()))
