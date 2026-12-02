"""Test the same pose twists against two earlier measured surfaces in both viewing directions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from evidencescene.tracking._observed_surface_comparison import Surface, direction
from evidencescene.tracking._visible_surface import compare_surface_motion, surface_rivals
from cache_dex_s0 import digest
from changed_dex_errors import scoring_data, polar_so3, dex_frames
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison

ANGLES=np.arange(0,360,10)


def twists(source, cylinder):
    v=np.linalg.solve(source[:3,:3], cylinder["axis"])
    v/=np.linalg.norm(v)
    center=np.linalg.solve(source,np.r_[cylinder["center"],1])[:3]
    rotations=Rotation.from_rotvec(np.deg2rad(ANGLES)[:,None]*v).as_matrix()
    transforms=np.repeat(np.eye(4)[None],len(ANGLES),axis=0)
    transforms[:,:3,:3]=rotations
    transforms[:,:3,3]=center-rotations@center
    return transforms


def curves(anchor, current, moves):
    result=[]
    inverse=np.linalg.inv(moves)
    for fold in (False,True):
        values=direction(anchor,current,moves,fold)+direction(current,anchor,inverse,fold)
        _,conflict,support,color=values.T
        result.append((.3*support+.7*color-.4*conflict).tolist())
    return result


def choose(scores):
    peaks=np.argmax(scores,axis=1)
    winner=int(peaks[0])
    distance=np.abs((ANGLES-ANGLES[winner]+180)%360-180)
    if winner==0 or np.max(distance[peaks])>10:
        return None
    attained=scores[:,winner]
    rival=np.maximum(scores[:,0],scores[:,distance>=30].max(axis=1))
    return winner if np.all((attained>.5)&(attained-rival>.06)) else None


def observe(packet, raw, sensor):
    result=dict(accepted_axis=sensor["accepted"],reference=None,frames=[])
    if not sensor["accepted"]:
        return result
    if digest(packet)!=raw["archive_sha256"]:
        raise ValueError("packet changed")
    corrections=twists(np.asarray(raw["poses"][0]),sensor["models"][0])
    references=[]
    with ZipFile(packet) as z:
        k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"],dtype=float)
        seq=hashlib.sha256(k.tobytes())
        for i,ordinary in enumerate(raw["poses"]):
            stamp=f"{i:06d}"
            rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB)
            depth=decode(z,f"depth/{stamp}.png",-1)
            mask=decode(z,f"seg/{stamp}.png",-1)==raw["target"]
            key=hashlib.sha256(stamp.encode())
            for v in (rgb,depth,mask):
                key.update(v)
            seq.update(key.digest())
            if ordinary is None or (i not in (0,8) and (len(references)<2 or i<8)):
                continue
            current=Surface(SimpleNamespace(color_rgb=rgb,depth_mm=depth,mask=mask,intrinsics=k))
            if not current.ready:
                continue
            pose=np.asarray(ordinary)
            if i==0:
                references.append((current,np.linalg.inv(pose)))
            elif i==8 and references:
                anchor,inv=references[0]
                result["reference"]=compare_surface_motion(anchor,current,pose@inv,surface_rivals(anchor))
                if result["reference"] is not None:
                    references.append((current,np.linalg.inv(pose)))
            elif len(references)==2:
                poses=pose@corrections
                scores=np.array([row for anchor,inv in references for row in curves(anchor,current,poses@inv)])
                winner=choose(scores)
                result["frames"].append(dict(frame=i,scores=scores.tolist(),angle=int(ANGLES[winner]) if winner is not None else None,
                                             choice=poses[winner].tolist() if winner is not None else None))
        if seq.hexdigest()!=raw["decoded_inputs_sha256"]:
            raise ValueError("different decoded observations")
    return result


def run(cache,work,action):
    cv2.setNumThreads(1)
    public=HERE/"measured-first-axis/public.json"
    sensor={r["stream"]:r for r in json.loads(public.read_bytes())}
    base=HERE.parents[2]/"reciprocal-fresh/reachable-sdk"
    roster={r["stream"]:r for r in json.loads((base/"verified.json").read_bytes())["rows"] if r["group"]=="opened"}
    if len(roster)!=48 or roster.keys()!=sensor.keys():
        raise ValueError("different enrollment")
    rows,meshes=[],{}
    catalog=catalog_inputs()
    with tarfile.open(base/"trajectories.tar.gz") as archive:
        for name,prior in roster.items():
            blob=archive.extractfile("trial/opened/"+name).read()
            if hashlib.sha256(blob).hexdigest()!=prior["sha256"] or sensor[name]["trajectory_sha256"]!=prior["sha256"]:
                raise ValueError("different SDK or axis source")
            raw=json.loads(gzip.decompress(blob))
            subject,session,camera,file=name.split("/")
            key=subject,session,camera,int(file.split(".")[0])
            folder,spec=catalog[key]
            out=work/name
            if action=="observe":
                if not out.exists():
                    packet=next((cache/folder/"inputs").glob("*"+raw["archive_sha256"]+".zip"))
                    evidence=observe(packet,raw,sensor[name]["sensor"])
                    out.parent.mkdir(parents=True,exist_ok=True)
                    temp=out.with_suffix(".pending")
                    temp.write_bytes(gzip.compress(json.dumps(dict(sha256=prior["sha256"],axes_sha256=digest(public),**evidence),
                                                               allow_nan=False).encode(),mtime=0))
                    temp.replace(out)
                continue
            evidence=json.loads(gzip.decompress(out.read_bytes()))
            if evidence["sha256"]!=prior["sha256"] or evidence["axes_sha256"]!=digest(public):
                raise ValueError("different sensor decisions")
            truth,mesh=scoring_data(cache,folder,*key,raw["frames"],spec,meshes)
            poses=list(raw["poses"])
            before=full_score(poses,truth,mesh)
            if before!=prior["trial"]:
                raise ValueError("different parent score")
            changed=[]
            for f in evidence["frames"]:
                idx=choose(np.asarray(f["scores"]))
                if (idx is None)!=(f["angle"] is None) or (idx is not None and int(ANGLES[idx])!=f["angle"]):
                    raise ValueError("angle cannot be reconstructed")
                if f["choice"] is not None:
                    changed.append(f["frame"])
                    poses[f["frame"]]=f["choice"]
            after=full_score(poses,truth,mesh)
            errors=[dex_frames([polar_so3(p) for p in seq],truth,mesh,metric) for seq,metric in ((raw["poses"],before),(poses,after))] if changed else []
            rows.append(dict(stream=name,subject=subject,session=session,sha256=digest(out),parent=before,trial=after,axis=evidence["accepted_axis"],
                             second=evidence["reference"] is not None,checks=len(evidence["frames"]),
                             changed=[dict(frame=i,old=errors[0].get(i),new=errors[1].get(i)) for i in changed]))
    if action=="score":
        root=HERE/"measured-twist-correction"
        root.mkdir(exist_ok=True)
        summary=publication_comparison(((r["subject"],r["session"],r["parent"],r["trial"]) for r in rows),{(r["subject"],r["session"]) for r in rows})
        with tarfile.open(root/"decisions.tar.gz","w:gz") as arc:
            for name in roster:
                arc.add(work/name,arcname=name)
        (root/"scores.json").write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("action",choices=["observe","score"])
    run(**vars(p.parse_args()))
