"""Challenge the primary with two causally witnessed stationary surfaces and score all 78 tracks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.tracking._visible_surface import verify
from run import HERE, output_name
sys.path.insert(0,str(HERE.parent/"moving-camera/native-development/shared-start-errors"))
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from score_metric_challenges import HERE as ERRORS, catalog_inputs
from score_transfer import full_score, publication_comparison
from replay_dex_observations import decode
from cache_dex_s0 import digest


def trajectory(packet, raw):
    if digest(packet)!=raw["archive_sha256"]:
        raise ValueError("wrong packet")
    poses=list(raw["poses"])
    checks=[]
    initial=secondary=source_time=center=None
    with ZipFile(packet) as z:
        info=json.loads(z.read("camera.json"))
        k=np.asarray(info["intrinsics"],dtype=np.float64)
        sequence=hashlib.sha256(k.tobytes())
        for i,ordinary in enumerate(raw["poses"]):
            stamp=f"{i:06d}"
            frame=SimpleNamespace(mask=decode(z,f"seg/{stamp}.png",-1)==raw["target"],
                                  depth_mm=decode(z,f"depth/{stamp}.png",-1),intrinsics=k,
                                  color_rgb=cv2.cvtColor(decode(z,f"rgb/{stamp}.jpg",1),cv2.COLOR_BGR2RGB))
            h=hashlib.sha256(stamp.encode())
            for a in (frame.color_rgb,frame.depth_mm,frame.mask):
                h.update(a)
            sequence.update(h.digest())
            if i==0:
                y,x=np.nonzero(frame.mask&(frame.depth_mm>0))
                if len(x) and ordinary is not None:
                    p=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(k).T
                    center=np.median(p*(.001*frame.depth_mm[y,x])[:,None],axis=0)
                    initial=frame
                continue
            if initial is None or i<4:
                continue
            if secondary is None:
                proof=verify(initial,frame)
                if proof is not None:
                    secondary,source_time=frame,i
                continue
            if ordinary is not None:
                m=np.asarray(ordinary)@np.linalg.inv(poses[0])
                angle=np.degrees(np.arccos(np.clip((np.trace(m[:3,:3])-1)/2,-1,1)))
                delta=np.linalg.norm((m[:3,:3]-np.eye(3))@center+m[:3,3])
                if angle<5 and delta<.012:
                    continue
            first=verify(initial,frame)
            if first is None:
                continue
            second=verify(secondary,frame)
            if second is not None:
                poses[i]=poses[0]
                checks.append(dict(frame=i,source=source_time,initial_link=proof,initial_check=first,secondary_check=second))
    if sequence.hexdigest()!=raw["decoded_inputs_sha256"]:
        raise ValueError("different decoded input")
    return dict(poses=poses,changes=checks,secondary=source_time,decoded_inputs_sha256=sequence.hexdigest())


def jobs(cache):
    fresh=cache/"dex-reciprocal-foreground-transfer"
    roster=json.loads((HERE/"roster.json").read_bytes())["targets"]
    ref={r["stream"]:r for r in json.loads((HERE/"verified.json").read_bytes())["rows"]}
    for spec in roster:
        name=output_name(spec)
        baseline=ref[str(name)]
        yield ("fresh",name,spec,fresh.name,(fresh/"trajectories/889d891"/name).read_bytes(),
               baseline["sha256"][1],baseline["candidate"],fresh/"inputs"/spec["filename"],spec["grasped"])
    panel=ERRORS/"reciprocal-guarded-grasped"
    catalog=catalog_inputs()
    with tarfile.open(panel/"grasped-trajectories.tar.gz") as arc:
        for r in json.loads((panel/"grasped.json").read_bytes())["rows"]:
            name=Path("{subject}/{recording}/{camera}/{target}.json.gz".format_map(r))
            folder,spec=catalog[r["subject"],r["recording"],r["camera"],r["target"]]
            blob=arc.extractfile(str(name)).read()
            sha=json.loads(gzip.decompress(blob))["archive_sha256"]
            packet=next((cache/folder/"inputs").glob("*"+sha+".zip"))
            yield "opened",name,spec,folder,blob,r["sha256"],r["candidate"],packet,True


def run(cache,work,action,out):
    rows=[]
    meshes={}
    cv2.setNumThreads(1)
    for group,name,spec,folder,blob,sha,baseline,packet,grasped in jobs(cache):
        if hashlib.sha256(blob).hexdigest()!=sha:
            raise ValueError("different primary stream")
        raw=json.loads(gzip.decompress(blob))
        path=work/group/name
        if action=="replay":
            if not path.exists():
                trial=trajectory(packet,raw)
                trial["parent_sha256"]=sha
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(".tmp")
                tmp.write_bytes(gzip.compress(json.dumps(trial,allow_nan=False).encode(),mtime=0))
                tmp.replace(path)
            print(f"completed {group} {name}",flush=True)
            continue
        trial=json.loads(gzip.decompress(path.read_bytes()))
        if trial["parent_sha256"]!=sha or trial["decoded_inputs_sha256"]!=raw["decoded_inputs_sha256"]:
            raise ValueError("different stored decision")
        subject,session,camera,target=name.parts
        truth,mesh=scoring_data(cache,folder,subject,session,camera,int(Path(target).name.split(".")[0]),raw["frames"],spec,meshes)
        a,b=[full_score(s["poses"],truth,mesh) for s in (raw,trial)]
        if a!=baseline:
            raise ValueError("changed baseline score")
        indices=[i for i,(p,q) in enumerate(zip(raw["poses"],trial["poses"],strict=True)) if p!=q]
        if indices!=[v["frame"] for v in trial["changes"]]:
            raise ValueError("unaccounted change")
        errors=[dex_frames([polar_so3(p) for p in s["poses"]],truth,mesh,metric) for s,metric in ((raw,a),(trial,b))]
        rows.append(dict(group=group,stream=str(name),subject=subject,session=session,grasped=grasped,
                         parent=a,trial=b,changes=[dict(frame=i,old=errors[0].get(i),new=errors[1].get(i)) for i in indices],
                         trajectory_sha256=digest(path)))
    if action=="replay":
        return
    if len(rows)!=78:
        raise ValueError("incomplete transfer")
    summary={}
    for group in ("fresh","opened"):
        part=[r for r in rows if r["group"]==group]
        summary[group]=publication_comparison(((r["subject"],r["session"],r["parent"],r["trial"]) for r in part),
                                             {(r["subject"],r["session"]) for r in part})
    out.mkdir(exist_ok=True)
    with tarfile.open(out/"trajectories.tar.gz","w:gz") as arc:
        for row in rows:
            name=Path(row["group"])/row["stream"]
            arc.add(work/name,arcname=str(name))
    (out/"scores.json").write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","work","out"):
        p.add_argument(key,type=Path)
    p.add_argument("action",choices=("replay","score"))
    run(**vars(p.parse_args()))
