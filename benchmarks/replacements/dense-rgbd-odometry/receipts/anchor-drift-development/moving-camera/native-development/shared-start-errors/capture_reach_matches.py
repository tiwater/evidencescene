"""Freeze public optical-flow pairs and verify the previously measured sample counts."""
import argparse
import gzip
import io
import json
import os
from pathlib import Path
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.tracking._context_rgbd_flow import load_model, crop
from evidencescene.tracking._reciprocal_foreground_pose import ForegroundSource, ForegroundCrop, matched_points
from cache_dex_s0 import digest
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs


def capture(cache,out):
    model=load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    catalog=catalog_inputs()
    panel=HERE/"expanded-source-grasped"
    scores=json.loads((panel/"scores.json").read_bytes())
    cv2.setNumThreads(1)
    manifest=[]
    out.mkdir(exist_ok=True)
    with tarfile.open(panel/"decisions.tar.gz") as frozen:
        for row in scores["rows"]:
            name=row["stream"]
            blob=frozen.extractfile(name).read()
            import hashlib
            if hashlib.sha256(blob).hexdigest()!=row["sha256"]:
                raise ValueError("different registered edges")
            data=json.loads(gzip.decompress(blob))
            if not data["frames"]:
                continue
            subject,session,camera,filename=name.split("/")
            target=int(filename.split(".")[0])
            folder,_=catalog[subject,session,camera,target]
            packet,=(cache/folder/"inputs").glob(f"{session}-{camera}-*.zip")
            sha=digest(packet)
            if not packet.stem.endswith(sha):
                raise ValueError("unexpected sensor packet")
            needed={f["frame"]:[e for e in f["edges"] if e["lag"]<=16] for f in data["frames"]}
            source_indices={e["source"] for edges in needed.values() for e in edges}
            sources={}
            groups={}
            counts=[]
            with ZipFile(packet) as z:
                for i in range(json.loads(z.read("camera.json"))["frames"]):
                    if i not in needed and i not in source_indices:
                        continue
                    frame=SimpleNamespace(color_rgb=cv2.cvtColor(decode(z,f"rgb/{i:06d}.jpg",1),cv2.COLOR_BGR2RGB),
                                          depth_mm=decode(z,f"depth/{i:06d}.png",-1),
                                          mask=decode(z,f"seg/{i:06d}.png",-1)==target,evidence_hash=f"capture-{i}")
                    if i in source_indices:
                        sources[i]=ForegroundSource.observe(frame,i,np.eye(4))
                    if needed.get(i):
                        view=ForegroundCrop(*crop(frame))
                        for edge in needed[i]:
                            j=edge["source"]
                            a,b,az,bz=matched_points(sources[j],view,frame,model)
                            if (len(a),int((az>0).sum()),int((bz>0).sum()))!=(edge["matched"],edge["source_depth"],edge["target_depth"]):
                                raise ValueError("different measured optical flow")
                            groups[f"{j}_{i}"]=np.column_stack((a,b,az,bz))
                dest=out/(session+"-"+camera+"-"+str(target)+".npz")
                np.savez_compressed(dest,**groups)
                manifest.append(dict(stream=name,archive_sha256=sha,file=dest.name,sha256=digest(dest),pairs=len(groups),
                                     frames=sorted(needed),source_decision_sha256=row["sha256"]))
                print("captured",name,len(groups),flush=True)
    if sum(len(v["frames"]) for v in manifest)!=103:
        raise ValueError("incomplete omissions")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("out",type=Path)
    capture(**vars(p.parse_args()))
