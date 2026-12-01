"""Measure all admitted metric links from 32 raw, ordinary, causal sources before independent scoring."""
import argparse
from collections import deque
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking._context_rgbd_flow import crop, load_model
from evidencescene.tracking._reciprocal_foreground_pose import ForegroundCrop, ForegroundSource, disagreement, matched_points, metric_motion
from audit_metric_panel import bits
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison


def choose(edges, allowed):
    eligible=sorted((e for e in edges if e["lag"] in allowed and "pose" in e),
                    key=lambda e:(-min(e["support"]),-e["source"]))
    for j,first in enumerate(eligible):
        for second in eligible[j+1:]:
            if abs(first["source"]-second["source"])<4:
                continue
            center=(np.asarray(first["center"])+second["center"])/2
            angle,dist=disagreement(np.asarray(first["pose"]),np.asarray(second["pose"]),center)
            if angle<=5 and dist<=.010:
                return dict(sources=[first["source"],second["source"]],pose=first["pose"],angle_deg=angle,center_m=dist)
    return None


def proposals(packet, ordinary, shipped, model):
    archive=ordinary["archive_sha256"]
    if digest(packet)!=archive or archive!=shipped["archive_sha256"]:
        raise ValueError("unmatched input")
    sources=deque(maxlen=32)
    frames=[]
    with ZipFile(packet) as z:
        k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"],dtype=np.float64)
        sequence=hashlib.sha256(k.tobytes())
        for i,p in enumerate(ordinary["poses"]):
            stamp=f"{i:06d}"
            rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB)
            depth=decode(z,f"depth/{stamp}.png",-1)
            mask=decode(z,f"seg/{stamp}.png",-1)==ordinary["target"]
            h=hashlib.sha256(stamp.encode())
            for a in (rgb,depth,mask):
                h.update(a)
            sequence.update(h.digest())
            t=1_000_000_000+i*33_333_333
            frame=RegisteredBundleTrackInput(("dexycb",archive,"cam","epoch","color","rgbd",ordinary["target"]),
                                             t,t,rgb,depth,mask,k,h.hexdigest())
            while sources and i-sources[0].index>32:
                sources.popleft()
            if p is not None:
                view=ForegroundSource.observe(frame,i,np.asarray(p))
                if view is not None:
                    sources.append(view)
            elif shipped["poses"][i] is None:
                current=crop(frame)
                edges=[]
                if current is not None and len(sources)>=2 and sources[-1].index-sources[0].index>=4:
                    now=ForegroundCrop(*current)
                    for ref in sources:
                        start=perf_counter()
                        matches=matched_points(ref,now,frame,model)
                        fit=metric_motion(k,*matches)
                        e=dict(source=ref.index,lag=i-ref.index,matched=len(matches[0]),
                               source_depth=int((matches[2]>0).sum()),target_depth=int((matches[3]>0).sum()),
                               elapsed_ms=1000*(perf_counter()-start))
                        if fit is not None:
                            motion,center,fractions=fit
                            e.update(motion=motion.tolist(),pose=(motion@ref.pose).tolist(),
                                     center=np.linalg.solve(ref.pose,np.r_[center,1.0])[:3].tolist(),
                                     support=fractions,source_hash=ref.digest)
                        edges.append(e)
                if choose(edges,{1,2,4,8,16}) is not None:
                    raise ValueError(f"original rule disagrees at {i}")
                frames.append(dict(frame=i,target_hash=frame.evidence_hash,sources=[s.index for s in sources],
                                   edges=edges,all16=choose(edges,range(1,17)),all32=choose(edges,range(1,33))))
    if sequence.hexdigest()!=ordinary["decoded_inputs_sha256"]:
        raise ValueError("different decoded observations")
    return frames


def run(cache,work,mode):
    base,shipped=[HERE/n for n in ("continuity-grasped","reciprocal-guarded-grasped")]
    def indexed(path):
        return {"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r
                for r in json.loads((path/"grasped.json").read_bytes())["rows"]}
    parent,records=indexed(base),indexed(shipped)
    catalog=catalog_inputs()
    gaps=json.loads(gzip.decompress((shipped/"gap-profile.json.gz").read_bytes()))
    native={r["stream"]:{o["frame"]:o for o in r["native_only"]} for r in gaps["tracks"]}
    mesh_cache={}
    model=None
    rows=[]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    with tarfile.open(base/"grasped-trajectories.tar.gz") as a,tarfile.open(shipped/"grasped-trajectories.tar.gz") as b:
        for name,r in records.items():
            blobs=[t.extractfile(name).read() for t in (a,b)]
            if [hashlib.sha256(blob).hexdigest() for blob in blobs]!=[parent[name]["sha256"],r["sha256"]]:
                raise ValueError("different original trajectory")
            ordinary,current=[json.loads(gzip.decompress(blob)) for blob in blobs]
            key=r["subject"],r["recording"],r["camera"],r["target"]
            folder,spec=catalog[key]
            out=work/name
            if mode=="replay":
                if out.exists():
                    continue
                frames=[]
                if any(x is None for x in current["poses"]):
                    if model is None:
                        model=load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
                    packet=next((cache/folder/"inputs").glob("*"+current["archive_sha256"]+".zip"))
                    frames=proposals(packet,ordinary,current,model)
                out.parent.mkdir(parents=True,exist_ok=True)
                tmp=out.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(json.dumps(dict(frames=frames,parent_sha256=r["sha256"],
                                                               ordinary_sha256=parent[name]["sha256"]),allow_nan=False).encode(),mtime=0))
                tmp.replace(out)
                print("verified",name,flush=True)
                continue
            result=json.loads(gzip.decompress(out.read_bytes()))
            if result["parent_sha256"]!=r["sha256"] or result["ordinary_sha256"]!=parent[name]["sha256"]:
                raise ValueError("unmatched decision")
            if [o["frame"] for o in result["frames"]]!=[i for i,p in enumerate(current["poses"]) if p is None]:
                raise ValueError("omission roster differs")
            truth,mesh=scoring_data(cache,folder,*key,current["frames"],spec,mesh_cache)
            row=dict(stream=name,subject=key[0],session=key[1],parent=r["candidate"],native=r["native_t4"],sha256=digest(out))
            for arm in ("all16","all32"):
                poses=list(current["poses"])
                additions=[o for o in result["frames"] if o[arm]]
                for o in additions:
                    if bits(poses[o["frame"]]) is not None:
                        raise ValueError("ordinary output replaced")
                    poses[o["frame"]]=o[arm]["pose"]
                metric=full_score(poses,truth,mesh)
                errors=dex_frames([polar_so3(p) for p in poses],truth,mesh,metric) if additions else {}
                row[arm]=metric
                row[arm+"_added"]=[dict(frame=o["frame"],sources=o[arm]["sources"],sdk=errors.get(o["frame"]),
                                         native=native[name].get(o["frame"])) for o in additions]
            rows.append(row)
    if mode=="score":
        if len(rows)!=48:
            raise ValueError("incomplete enrollment")
        out=HERE/"expanded-source-grasped"
        out.mkdir(exist_ok=True)
        result={}
        for arm in ("all16","all32"):
            result[arm]={}
            for base_arm in ("parent","native"):
                result[arm][base_arm]=publication_comparison(((r["subject"],r["session"],r[base_arm],r[arm]) for r in rows),
                                                             {(r["subject"],r["session"]) for r in rows})
        with tarfile.open(out/"decisions.tar.gz","w:gz") as arc:
            for r in rows:
                arc.add(work/r["stream"],arcname=r["stream"])
        (out/"scores.json").write_text(json.dumps(dict(rows=rows,summary=result),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("mode",choices=("replay","score"))
    run(**vars(p.parse_args()))
