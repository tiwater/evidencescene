"""Follow two fixed causal query banks and independently test their metric poses on opened grasps."""
import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from tapnet.torch.tapir_model import TAPIR

from evidencescene.tracking._reciprocal_foreground_pose import metric_motion, disagreement
from evidencescene.tracking._temporal_bearing_pose import project
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison

WEIGHTS = "87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f"
TAPNET = "ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b"


def query_pixels(rgb, mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return np.empty((0, 2), dtype=np.float32)
    score = cv2.cornerMinEigenVal(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 3)[y, x]
    cell = ((y-y.min()) * 12 // (np.ptp(y)+1)) * 12 + (x-x.min()) * 12 // (np.ptp(x)+1)
    ordered = np.lexsort((-score, cell))
    first = ordered[np.unique(cell[ordered], return_index=True)[1]]
    keep = first[np.linspace(0, len(first)-1, min(128, len(first)), dtype=int)]
    return np.column_stack((x[keep], y[keep])).astype(np.float32)


@dataclass
class Bank:
    index: int
    pixels: np.ndarray
    depth: np.ndarray
    color: np.ndarray
    source_pose: np.ndarray
    features: object
    context: list
    certified: bool

    @classmethod
    def create(cls, model, frames, grids, frame, rgb, mask, depth, scale, origin, pose, certified):
        p = query_pixels(rgb, mask)
        if len(p) < 12 or pose is None:
            return None
        x, y = p.astype(int).T
        uv = p * scale + origin
        coords = np.column_stack((np.zeros(len(uv)), uv[:, 1], uv[:, 0])).astype(np.float32)
        features = model.get_query_features(frames, is_training=False, query_points=torch.from_numpy(coords)[None].cuda(), feature_grids=grids)
        context = model.construct_initial_causal_state(len(p), len(features.resolutions)-1)
        context = [{k: v.to("cuda") for k, v in block.items()} for block in context]
        return cls(frame, p, depth[y,x], rgb[y,x], np.asarray(pose), features, context, certified)

    def follow(self, model, frames, grids, rgb, depth, mask, scale, origin):
        pred = model.estimate_trajectories(frames.shape[-3:-1], is_training=False, feature_grids=grids, query_features=self.features,
                                           query_points_in_video=None, query_chunk_size=64, causal_context=self.context, get_causal_context=True)
        self.context = pred["causal_context"]
        uv = pred["tracks"][-1][0, :, 0].cpu().numpy()
        confidence = ((1-pred["occlusion"][-1].sigmoid())*(1-pred["expected_dist"][-1].sigmoid()))[0, :, 0].cpu().numpy()
        q = (uv-origin)/scale
        h, w = mask.shape
        x, y = np.rint(q).astype(int).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0,w-1), y.clip(0,h-1)
        good = (confidence > .5) & inside & mask[y,x] & (np.max(np.abs(self.color.astype(int)-rgb[y,x]), axis=1)<45)
        return self.pixels[good], q[good], self.depth[good], depth[y[good],x[good]]


def preference(relative_old, relative, k, matches):
    p, q, sd, td = matches
    x, y = np.rint(p).astype(int).T
    fold = (x//7+2*(y//7))%4 == 0
    support = []
    for pts, dst, depth, old, new in ((p,q,sd,relative_old,relative), (q,p,td,np.linalg.inv(relative_old),np.linalg.inv(relative))):
        xyz = (np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(k).T) * (.001*depth[:,None])
        counts = []
        for motion in (old, new):
            px, z = project(xyz, motion, k)
            hit = (z>0) & (np.linalg.norm(px-dst,axis=1)<2.5)
            counts.append([float(hit[side & (depth>0)].mean()) for side in (fold, ~fold)])
        support.append(counts)
    preferred = all(min(new) >= .8 and max(old) <= .5 for old, new in support)
    return preferred, support


@torch.inference_mode()
def observe(packet, raw, model):
    if digest(packet) != raw["archive_sha256"]:
        raise ValueError("sensor packet changed")
    banks, decisions = [], []
    fallback_crop = (256/640, np.array([-.3, 31.7]))
    with ZipFile(packet) as z:
        k = np.asarray(json.loads(z.read("camera.json"))["intrinsics"], dtype=float)
        seq = hashlib.sha256(k.tobytes())
        for i, ordinary in enumerate(raw["poses"]):
            stamp = f"{i:06d}"
            rgb = cv2.cvtColor(decode(z, f"rgb/{stamp}.jpg", 1), cv2.COLOR_BGR2RGB)
            depth = decode(z, f"depth/{stamp}.png", -1)
            mask = decode(z, f"seg/{stamp}.png", -1) == raw["target"]
            h = hashlib.sha256(stamp.encode())
            for grid in (rgb,depth,mask):
                h.update(grid)
            seq.update(h.digest())
            x, y, w, height = cv2.boundingRect(np.uint8(mask))
            if min(w,height) >= 4:
                scale = 256/(max(w,height)*1.8)
                origin = 127.5 - scale*np.array([x+(w-1)*.5,y+(height-1)*.5])
                fallback_crop = (scale, origin)
            scale, origin = fallback_crop
            image = cv2.warpAffine(rgb,np.column_stack((np.eye(2)*scale,origin)),(256,256))
            frames = torch.from_numpy(image).cuda().float()[None,None]/127.5-1
            grids = model.get_feature_grids(frames,is_training=False)
            proposals = []
            record = dict(frame=i, edges=[])
            linked = False
            for bank in banks:
                matches = bank.follow(model,frames,grids,rgb,depth,mask,scale,origin)
                evidence = dict(source=bank.index, matches=len(matches[0]), depths=[int(np.count_nonzero(v)) for v in matches[2:]])
                record["edges"].append(evidence)
                candidate = metric_motion(k,*matches)
                if candidate is None:
                    continue
                relative, center, fractions = candidate
                pose = relative @ bank.source_pose
                center_object = np.linalg.solve(bank.source_pose, np.r_[center,1])[:3]
                preferred = True
                if ordinary is not None:
                    degrees, distance = disagreement(pose, np.asarray(ordinary), center_object)
                    if bank.index == 0:
                        linked = degrees<=5 and distance<=.010
                    preferred, support = preference(np.asarray(ordinary) @ np.linalg.inv(bank.source_pose),relative,k,matches)
                    evidence.update(degrees_vs_issued=degrees,m_vs_issued=distance,pixel_support=support)
                evidence.update(pose=pose.tolist(),support=fractions,certified=bool(bank.certified),preferred=preferred)
                if bank.certified and preferred:
                    proposals.append((min(fractions),pose,center_object))
            if len(proposals) == 2:
                (_, a, ca), (_, b, cb) = sorted(proposals, key=lambda p: -p[0])
                degrees, distance = disagreement(a,b,(ca+cb)/2)
                if degrees<=5 and distance<=.010:
                    record.update(choice=a.tolist(),angle_deg=degrees,distance_m=distance)
            if i in (0,8):
                new = Bank.create(model,frames,grids,i,rgb,mask,depth,scale,origin,ordinary,i==0 or linked)
                if new is not None:
                    banks.append(new)
                    record["initialized"] = dict(points=len(new.pixels),certified=new.certified)
            decisions.append(record)
        if seq.hexdigest()!=raw["decoded_inputs_sha256"]:
            raise ValueError("public observation digest differs")
    return decisions


def run(cache, work, action, count, output_root=None):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    base = HERE.parents[2]/"reciprocal-fresh/reachable-sdk"
    validated = {r["stream"]:r for r in json.loads((base/"verified.json").read_bytes())["rows"] if r["group"]=="opened"}
    selected = [name for name in sorted(validated) if name.split("/")[1] in ("20200813_154029","20200813_154304")]
    if len(selected)!=4 or len(validated)!=48:
        raise ValueError("changed roster")
    names = (selected+[name for name in sorted(validated) if name not in selected])[:count]
    catalog = catalog_inputs()
    meshes, rows = {}, []
    model = None
    if action=="observe":
        source = cache/"online-feature-model/tapnet"
        path = cache/"online-feature-model/causal_bootstapir.pt"
        if (digest(path)!=WEIGHTS or subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()!=TAPNET or
            subprocess.run(["git","-C",str(source),"diff","--quiet","HEAD","--","tapnet"]).returncode):
            raise ValueError("model source or weights changed")
        model = TAPIR(pyramid_level=1,use_casual_conv=True)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        model=model.cuda().eval()
    with tarfile.open(base/"trajectories.tar.gz") as archive:
        for name in names:
            blob=archive.extractfile("trial/opened/"+name).read()
            sha=hashlib.sha256(blob).hexdigest()
            if sha!=validated[name]["sha256"]:
                raise ValueError("different SDK control")
            raw=json.loads(gzip.decompress(blob))
            subject,session,camera,file=name.split("/")
            key=subject,session,camera,int(file.split(".")[0])
            folder,spec=catalog[key]
            out=work/name
            if action=="observe":
                if not out.exists():
                    packet=next((cache/folder/"inputs").glob("*"+raw["archive_sha256"]+".zip"))
                    start=time.perf_counter()
                    decisions=observe(packet,raw,model)
                    out.parent.mkdir(parents=True,exist_ok=True)
                    temp=out.with_suffix(".pending")
                    temp.write_bytes(gzip.compress(json.dumps(dict(decisions=decisions,source_sha256=sha,model_sha256=WEIGHTS,
                                                                 tapnet=TAPNET,wall_s=time.perf_counter()-start),allow_nan=False).encode(),mtime=0))
                    temp.replace(out)
                print("observed",name,flush=True)
                continue
            result=json.loads(gzip.decompress(out.read_bytes()))
            if result["source_sha256"]!=sha or result["model_sha256"]!=WEIGHTS or result["tapnet"]!=TAPNET:
                raise ValueError("different frozen matcher")
            truth,mesh=scoring_data(cache,folder,*key,raw["frames"],spec,meshes)
            parent=full_score(raw["poses"],truth,mesh)
            if parent!=validated[name]["trial"]:
                raise ValueError("parent score differs")
            poses=list(raw["poses"])
            changes=[]
            admitted=[0,0]
            for i,record in enumerate(result["decisions"]):
                if record["frame"]!=i:
                    raise ValueError("missing observation")
                for e in record["edges"]:
                    if "pose" in e: admitted[int(e["source"]==8)]+=1
                if "choice" in record:
                    poses[i]=record["choice"]
                    changes.append(i)
            trial=full_score(poses,truth,mesh)
            errors=[dex_frames([polar_so3(p) for p in trajectory],truth,mesh,m) for trajectory,m in ((raw["poses"],parent),(poses,trial))] if changes else []
            rows.append(dict(stream=name,subject=subject,session=session,parent=parent,trial=trial,sha256=digest(out),metric_fits=admitted,
                             certified_second=result["decisions"][8].get("initialized",{}).get("certified",False),
                             changes=[dict(frame=i,old=errors[0].get(i),new=errors[1].get(i)) for i in changes]))
    if action=="score":
        output=(output_root if output_root is not None else HERE/"causal-grasp-queries")/str(count)
        output.mkdir(parents=True,exist_ok=True)
        summary=publication_comparison(((r["subject"],r["session"],r["parent"],r["trial"]) for r in rows),{(r["subject"],r["session"]) for r in rows})
        with tarfile.open(output/"decisions.tar.gz","w:gz") as arc:
            for name in names:
                arc.add(work/name,arcname=name)
        (output/"scores.json").write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("action",choices=["observe","score"])
    parser.add_argument("count",type=int,choices=[4,48])
    run(**vars(parser.parse_args()))
