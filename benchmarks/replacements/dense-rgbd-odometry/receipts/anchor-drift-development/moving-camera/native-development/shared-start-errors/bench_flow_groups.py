"""Time the same observed target pairs serially and in bounded batches; audit downstream pose effects."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from evidencescene.tracking import _reciprocal_foreground_pose as recovery
from evidencescene.tracking._exterior_range_flow import _dense_pair
from evidencescene.tracking._context_rgbd_flow import load_model, crop
from audit_metric_panel import bits
from cache_dex_s0 import digest
from measure_source_reach import choose
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs


def group_flow(refs,now,model):
    if len(refs)==1:
        return [_dense_pair(refs[0].crop,now,model)]
    images=np.stack([v for ref in refs for v in (ref.crop.image,now.image)])
    rgb=torch.from_numpy(images).to("cuda").permute(0,3,1,2).contiguous().float()/127.5-1
    reverse=rgb.reshape(len(refs),2,*rgb.shape[1:]).flip(1).reshape_as(rgb)
    with torch.inference_mode():
        tensor=model(rgb,reverse,num_flow_updates=12)[-1]
        data=tensor.permute(0,2,3,1).cpu().numpy()
        return list(data.reshape(len(refs),2,*data.shape[1:]))


def timed(sources,now,model,limit):
    for n in {min(len(sources),limit),len(sources)%limit}-{0}:
        if n not in timed.warmed:
            group_flow(sources[:n],now,model)
            timed.warmed.add(n)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    flows=[]
    for offset in range(0,len(sources),limit):
        flows.extend(group_flow(sources[offset:offset+limit],now,model))
    torch.cuda.synchronize()
    return flows,1000*(perf_counter()-start),torch.cuda.max_memory_allocated()/1048576


timed.warmed=set()


def run(cache):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    model=load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    panel=HERE/"expanded-source-grasped"
    cap=cache/"reach-input-attribution"
    manifest=json.loads((cap/"manifest.json").read_bytes())
    catalog=catalog_inputs()
    rows=[]
    observation=0
    with tarfile.open(panel/"decisions.tar.gz") as decisions,tarfile.open(HERE/"continuity-grasped/grasped-trajectories.tar.gz") as roots:
        for stream in manifest:
            name=stream["stream"]
            blob=decisions.extractfile(name).read()
            if hashlib.sha256(blob).hexdigest()!=stream["source_decision_sha256"]:
                raise ValueError("different edge roster")
            orig=json.loads(gzip.decompress(blob))
            root_bytes=roots.extractfile(name).read()
            if hashlib.sha256(root_bytes).hexdigest()!=orig["ordinary_sha256"]:
                raise ValueError("different source matrix")
            root=json.loads(gzip.decompress(root_bytes))
            subject,session,camera,file=name.split("/")
            target=int(file.split(".")[0])
            folder,_=catalog[subject,session,camera,target]
            packet=next((cache/folder/"inputs").glob("*"+stream["archive_sha256"]+".zip"))
            if digest(packet)!=stream["archive_sha256"] or digest(cap/stream["file"])!=stream["sha256"]:
                raise ValueError("different public data")
            schedule={f["frame"]:f for f in orig["frames"]}
            sources_needed={e["source"] for f in orig["frames"] for e in f["edges"] if e["lag"]<=16}
            sources={}
            with ZipFile(packet) as z,np.load(cap/stream["file"]) as archived:
                info=json.loads(z.read("camera.json")); k=np.asarray(info["intrinsics"],dtype=np.float64)
                for i in range(info["frames"]):
                    if i not in schedule and i not in sources_needed:
                        continue
                    stamp=f"{i:06d}"
                    frame=SimpleNamespace(color_rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB),
                                         mask=decode(z,f"seg/{stamp}.png",-1)==target,depth_mm=decode(z,f"depth/{stamp}.png",-1),
                                         evidence_hash=stamp)
                    if i in sources_needed:
                        sources[i]=recovery.ForegroundSource.observe(frame,i,np.asarray(root["poses"][i]))
                    if i not in schedule:
                        continue
                    fixed=schedule[i]
                    refs=[sources[e["source"]] for e in fixed["edges"] if e["lag"]<=16]
                    if not refs:
                        continue
                    now=recovery.ForegroundCrop(*crop(frame))
                    order=([1,2,4],[2,4,1],[4,1,2])[observation%3]
                    observation+=1
                    arms={}
                    for size in order:
                        fields,ms,peak=timed(refs,now,model,size)
                        valid=[]
                        counts=[]
                        for ref,field in zip(refs,fields,strict=True):
                            with patch.object(recovery,"_dense_pair",return_value=field):
                                matches=recovery.matched_points(ref,now,frame,model)
                            candidate=np.column_stack(matches)
                            prior=archived[f"{ref.index}_{i}"]
                            same=np.array_equal(candidate,prior)
                            if not same and size==1:
                                raise ValueError("serial matches differ from frozen capture")
                            fit=recovery.metric_motion(k,*matches)
                            counts.append(dict(source=ref.index,pixels=len(candidate),exact_matches=bool(same),fit=fit is not None))
                            if fit is not None:
                                motion,center,fractions=fit
                                valid.append(dict(lag=i-ref.index,source=ref.index,pose=(motion@ref.pose).tolist(),support=fractions,
                                                  center=np.linalg.solve(ref.pose,np.r_[center,1])[:3].tolist()))
                        chosen=choose(valid,range(1,17))
                        expected=fixed["all16"]
                        identical=bits(chosen["pose"] if chosen else None)==bits(expected["pose"] if expected else None)
                        if size==1 and not identical:
                            raise ValueError("serial decision differs from frozen result")
                        arms[size]=dict(ms=ms,torch_peak_mib=peak,sources=counts,selected=chosen,exact_pose=identical)
                    rows.append(dict(stream=name,frame=i,pairs=len(refs),order=order,arms=arms))
    if sum(r["pairs"] for r in rows)!=659:
        raise ValueError("incomplete flow workload")
    return dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    print(json.dumps(run(parser.parse_args().cache),allow_nan=False))
