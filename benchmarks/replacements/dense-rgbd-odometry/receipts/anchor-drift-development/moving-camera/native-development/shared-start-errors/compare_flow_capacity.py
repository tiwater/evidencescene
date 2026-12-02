"""Measure the marginal value of a larger frozen flow model after verifying the original SDK decisions."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_large

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking._context_rgbd_flow import load_model
from evidencescene.tracking._reciprocal_foreground_pose import ReciprocalForegroundRecovery
from audit_metric_panel import bits
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison

LARGE="ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322"


def models():
    location=Path.home()/".cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
    if digest(location)!=LARGE:
        raise ValueError("wrong large flow weights")
    large=raft_large(weights=None)
    large.load_state_dict(torch.load(location,map_location="cpu",weights_only=True))
    return load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"]),large.eval().cuda()


def compare(packet, base, shipped, networks):
    archive=base["archive_sha256"]
    if digest(packet)!=archive or shipped["archive_sha256"]!=archive:
        raise ValueError("wrong observations")
    banks=[ReciprocalForegroundRecovery(),ReciprocalForegroundRecovery()]
    outputs=list(shipped["poses"])
    additions=[]
    opportunities=[]
    with ZipFile(packet) as z:
        info=json.loads(z.read("camera.json"))
        k=np.asarray(info["intrinsics"],dtype=np.float64)
        sequence=hashlib.sha256(k.tobytes())
        for i,p in enumerate(base["poses"]):
            stamp=f"{i:06d}"
            rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB)
            depth=decode(z,f"depth/{stamp}.png",-1)
            mask=decode(z,f"seg/{stamp}.png",-1)==base["target"]
            h=hashlib.sha256(stamp.encode())
            for part in (rgb,depth,mask):
                h.update(part)
            sequence.update(h.digest())
            t=1_000_000_000+i*33_333_333
            frame=RegisteredBundleTrackInput(("dexycb",archive,"cam","epoch","color","rgbd",base["target"]),t,t,rgb,depth,mask,k,h.hexdigest())
            pose=None if p is None else np.asarray(p)
            results=[]
            for bank,model in zip(banks,networks,strict=True):
                result=bank.update(frame,i,pose,lambda:model)
                results.append(result)
            first=p if results[0] is None else results[0][0]
            if bits(first)!=bits(shipped["poses"][i]):
                raise ValueError(f"small-model decision differs at {i}")
            if outputs[i] is None:
                sources=[s.index for s in banks[0].sources if i-s.index in (1,2,4,8,16)]
                opportunities.append(dict(frame=i,source_indices=sources,mask_area=int(mask.sum()),
                                          native_depth=int(np.count_nonzero(mask & (depth>0)))))
                if results[1] is not None:
                    outputs[i]=results[1][0].tolist()
                    additions.append(dict(frame=i,**results[1][1]))
    if sequence.hexdigest()!=base["decoded_inputs_sha256"] or sequence.hexdigest()!=shipped["decoded_inputs_sha256"]:
        raise ValueError("different decoded inputs")
    return dict(poses=outputs,additions=additions,opportunities=opportunities,archive_sha256=archive)


def run(cache,work,mode):
    directory=HERE/"reciprocal-guarded-grasped"
    panel=json.loads((directory/"grasped.json").read_bytes())["rows"]
    parent=HERE/"continuity-grasped"
    origins={"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r
             for r in json.loads((parent/"grasped.json").read_bytes())["rows"]}
    catalog=catalog_inputs()
    networks=None
    rows=[]
    meshes={}
    gaps=json.loads(gzip.decompress((directory/"gap-profile.json.gz").read_bytes()))
    native={r["stream"]:{f["frame"]:f for f in r["native_only"]} for r in gaps["tracks"]}
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    with tarfile.open(parent/"grasped-trajectories.tar.gz") as old, tarfile.open(directory/"grasped-trajectories.tar.gz") as current:
        for reg in panel:
            key=reg["subject"],reg["recording"],reg["camera"],reg["target"]
            name="{subject}/{recording}/{camera}/{target}.json.gz".format_map(reg)
            blobs=[t.extractfile(name).read() for t in (old,current)]
            if [hashlib.sha256(b).hexdigest() for b in blobs]!=[origins[name]["sha256"],reg["sha256"]]:
                raise ValueError("different reference trajectory")
            base,shipped=[json.loads(gzip.decompress(b)) for b in blobs]
            folder,spec=catalog[key]
            path=work/name
            if mode=="replay":
                if path.exists():
                    continue
                if None not in base["poses"]:
                    if any(bits(a)!=bits(b) for a,b in zip(base["poses"],shipped["poses"],strict=True)):
                        raise ValueError("unexpected original change")
                    trial=dict(poses=shipped["poses"],additions=[],opportunities=[],archive_sha256=base["archive_sha256"])
                else:
                    if networks is None:
                        networks=models()
                    packet=next((cache/folder/"inputs").glob("*"+base["archive_sha256"]+".zip"))
                    trial=compare(packet,base,shipped,networks)
                trial["parent_sha256"]=reg["sha256"]
                trial["large_weights_sha256"]=LARGE
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(json.dumps(trial,allow_nan=False).encode(),mtime=0))
                tmp.replace(path)
                print(f"verified {name}",flush=True)
                continue
            trial=json.loads(gzip.decompress(path.read_bytes()))
            if trial["parent_sha256"]!=reg["sha256"] or trial["large_weights_sha256"]!=LARGE:
                raise ValueError("different worker")
            truth,mesh=scoring_data(cache,folder,*key,base["frames"],spec,meshes)
            metric=full_score(trial["poses"],truth,mesh)
            idx=[i for i,(p,q) in enumerate(zip(shipped["poses"],trial["poses"],strict=True)) if bits(p)!=bits(q)]
            if idx!=[c["frame"] for c in trial["additions"]] or any(shipped["poses"][i] is not None for i in idx):
                raise ValueError("unattributed change")
            errors=dex_frames([polar_so3(p) for p in trial["poses"]],truth,mesh,metric) if idx else {}
            rows.append(dict(stream=name,subject=key[0],session=key[1],sha256=digest(path),trial=metric,
                             parent=reg["candidate"],native=reg["native_t4"],opportunities=trial["opportunities"],
                             additions=[dict(frame=i,sdk=errors.get(i),native=native[name].get(i)) for i in idx]))
    if mode=="score":
        if len(rows)!=48:
            raise ValueError("incomplete roster")
        out=HERE/"large-flow-grasped"
        out.mkdir(exist_ok=True)
        summary={}
        for arm in ("parent","native"):
            summary[arm]=publication_comparison(((r["subject"],r["session"],r[arm],r["trial"]) for r in rows),
                                                 {(r["subject"],r["session"]) for r in rows})
        with tarfile.open(out/"trajectories.tar.gz","w:gz") as archive:
            for r in rows:
                archive.add(work/r["stream"],arcname=r["stream"])
        (out/"scores.json").write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("mode",choices=("replay","score"))
    run(**vars(parser.parse_args()))
