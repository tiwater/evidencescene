"""Compare two issued hypotheses on measured foreground points observed in front of historical exterior."""
import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial import cKDTree

from evidencescene.tracking._stationary_exterior_ranges import _Reference, _stationary_quadrants
from audit_metric_panel import bits
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison


def cloud(frame,k,extra=None):
    kernel=np.ones((3,3),np.uint8)
    inside=cv2.erode(frame.mask.astype(np.uint8),kernel)>0
    low=cv2.erode(frame.depth_mm,kernel)
    high=cv2.dilate(frame.depth_mm,kernel)
    valid=inside&(low>0)&(high-low<15)
    if extra is not None:
        valid&=extra
    y,x=np.nonzero(valid)
    cell=y//3*((frame.mask.shape[1]+2)//3)+x//3
    _,indices=np.unique(cell,return_index=True)
    x,y=x[indices],y[indices]
    pts=(np.c_[x,y,np.ones(len(y))]@np.linalg.inv(k).T)*(.001*frame.depth_mm[y,x])[:,None]
    return pts,(x//7+2*(y//7))%4==0


def check_frame(frame,view,exteriors,refs,ordinary,alternative,k):
    front=np.zeros(frame.mask.shape,bool)
    backgrounds=[]
    for j,old in exteriors:
        a,b=old.depth[::8,::8],view.depth[::8,::8]
        valid=old.exterior[::8,::8]&view.exterior[::8,::8]&(a>0)&(b>0)
        if valid.sum()<100 or np.mean(abs(a[valid].astype(int)-b[valid])<=12)<.8:
            continue
        if _stationary_quadrants(old,view)<3:
            continue
        front|=old.exterior&(old.depth.astype(int)-view.depth>=24)
        backgrounds.append(j)
    points,fold=cloud(frame,k,front)
    metrics=dict(backgrounds=backgrounds,points=int(len(points)),fold_counts=[int(fold.sum()),int((~fold).sum())],tests=[])
    if min(metrics["fold_counts"])<6:
        return False,metrics
    votes=[[],[]]
    for j,pose,tree in refs:
        fractions=[]
        for candidate in (ordinary,alternative):
            motion=pose@np.linalg.inv(candidate)
            xyz=points@motion[:3,:3].T+motion[:3,3]
            residual=tree.query(xyz,k=1)[0]
            fractions.append([float((residual[side]<=.012).mean()) for side in (fold,~fold)])
        for a in (0,1):
            if min(fractions[a])>=.6 and max(fractions[1-a])<=.2:
                votes[a].append(j)
        metrics["tests"].append(dict(source=j,support=fractions))
    metrics["votes"]=votes
    return not votes[0] and len(votes[1])>=2 and max(votes[1])-min(votes[1])>=4,metrics


def select(packet,base,alt,spaced):
    if digest(packet)!=base["archive_sha256"] or base["decoded_inputs_sha256"]!=alt["decoded_inputs_sha256"]:
        raise ValueError("different observation")
    first=[]
    latest=deque(maxlen=5 if spaced else 2)
    initial_exterior=prev_exterior=None
    poses=list(base["poses"])
    checks=[]
    with ZipFile(packet) as z:
        k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"],dtype=np.float64)
        for i,(ordinary,alternative) in enumerate(zip(base["poses"],alt["poses"],strict=True)):
            stamp=f"{i:06d}"
            frame=SimpleNamespace(color_rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB),
                                  depth_mm=decode(z,f"depth/{stamp}.png",-1),color_timestamp_ns=i,
                                  mask=decode(z,f"seg/{stamp}.png",-1)==base["target"])
            view=_Reference(frame)
            if ordinary is not None and alternative is not None:
                if bits(ordinary)==bits(alternative):
                    pts,_=cloud(frame,k)
                    if len(pts):
                        source=i,np.asarray(ordinary),cKDTree(pts)
                        if len(first)<2 and (not spaced or not first or i-first[0][0]>=4):
                            first.append(source)
                        latest.append(source)
                else:
                    exteriors={j:v for j,v in (v for v in (initial_exterior,prev_exterior) if v is not None)}
                    recent=list(latest)
                    if spaced and recent:
                        last=recent[-1]
                        earlier=next((v for v in reversed(recent[:-1]) if last[0]-v[0]>=4),None)
                        recent=[last] if earlier is None else [earlier,last]
                    refs={v[0]:v for v in (*first,*recent)}
                    ok,stats=check_frame(frame,view,exteriors.items(),refs.values(),ordinary,alternative,k)
                    if ok:
                        poses[i]=alternative
                    checks.append(dict(frame=i,changed=bool(ok),**stats))
            if i==0:
                initial_exterior=i,view
            prev_exterior=i,view
    return poses,checks


def run(cache,work,mode,spaced=False):
    dirs=[HERE/s for s in ("reciprocal-guarded-grasped","certified-exterior-grasped")]
    indexes=[{"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r
              for r in json.loads((p/"grasped.json").read_bytes())["rows"]} for p in dirs]
    catalog=catalog_inputs()
    rows=[]
    meshes={}
    with tarfile.open(dirs[0]/"grasped-trajectories.tar.gz") as a,tarfile.open(dirs[1]/"grasped-trajectories.tar.gz") as b:
        for name,r in indexes[0].items():
            blobs=[arc.extractfile(name).read() for arc in (a,b)]
            digests=[hashlib.sha256(blob).hexdigest() for blob in blobs]
            if digests!=[idx[name]["sha256"] for idx in indexes]:
                raise ValueError("different original streams")
            parent,alt=[json.loads(gzip.decompress(blob)) for blob in blobs]
            key=r["subject"],r["recording"],r["camera"],r["target"]
            folder,spec=catalog[key]
            output=work/name
            if mode=="replay":
                if any(x is not None and y is not None and bits(x)!=bits(y) for x,y in zip(parent["poses"],alt["poses"],strict=True)):
                    packet=next((cache/folder/"inputs").glob("*"+parent["archive_sha256"]+".zip"))
                    poses,checks=select(packet,parent,alt,spaced)
                else:
                    poses,checks=parent["poses"],[]
                output.parent.mkdir(parents=True,exist_ok=True)
                output.write_bytes(gzip.compress(json.dumps(dict(poses=poses,checks=checks,sha256=digests),allow_nan=False).encode(),mtime=0))
                continue
            trial=json.loads(gzip.decompress(output.read_bytes()))
            changed=[i for i,(x,y) in enumerate(zip(parent["poses"],trial["poses"],strict=True)) if bits(x)!=bits(y)]
            if trial["sha256"]!=digests or changed!=[c["frame"] for c in trial["checks"] if c["changed"]]:
                raise ValueError("different selection")
            truth,mesh=scoring_data(cache,folder,*key,parent["frames"],spec,meshes)
            scores=[full_score(s["poses"],truth,mesh) for s in (parent,trial)]
            errors=[dex_frames([polar_so3(p) for p in s["poses"]],truth,mesh,m) for s,m in zip((parent,trial),scores)] if changed else [{},{}]
            rows.append(dict(stream=name,subject=key[0],session=key[1],parent=scores[0],trial=scores[1],native=r["native_t4"],
                             sha256=digest(output),changes=[dict(frame=i,parent=errors[0].get(i),trial=errors[1].get(i)) for i in changed]))
    if mode=="score":
        if len(rows)!=48:
            raise ValueError("incomplete roster")
        out=HERE/("spaced-foreground-grasped" if spaced else "positive-foreground-grasped")
        out.mkdir(exist_ok=True)
        summary={a:publication_comparison(((r["subject"],r["session"],r[a],r["trial"]) for r in rows),
                                         {(r["subject"],r["session"]) for r in rows}) for a in ("parent","native")}
        with tarfile.open(out/"trajectories.tar.gz","w:gz") as archive:
            for r in rows:
                archive.add(work/r["stream"],arcname=r["stream"])
        (out/"scores.json").write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("mode",choices=("replay","score"))
    p.add_argument("--spaced",action="store_true")
    run(**vars(p.parse_args()))
