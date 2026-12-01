"""Independently score every added, altered or lost pose on the opened grasped-object panel."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from decompose import DEV
sys.path.insert(0,str(DEV/"depth-intervention"))
from score_transfer import scoring_data
from transfer_reentry import COHORTS
from qualify import polar_so3


def dex_frames(poses, truth, mesh, expected):
    # DexYCB stores finite-precision 3x4 transforms. Compute distances in
    # camera coordinates with the original matrices, as the reference scorer does.
    points = np.vstack([mesh.T, np.ones(len(mesh))])
    first = truth[0] @ points
    inv = None if poses[0] is None else np.linalg.inv(poses[0])
    result = {}
    for i, ref in enumerate(truth):
        if i == 0 or ref is None:
            continue
        row = dict(frame=i,credit=0.)
        if inv is not None and poses[i] is not None:
            motion = poses[i] @ inv
            delta = motion[:3] @ first - ref[:3] @ points
            add = np.linalg.norm(delta,axis=0).mean()
            center = delta.mean(axis=1)
            rotation = motion[:3,:3] @ truth[0][:3,:3]
            cos = (np.trace(rotation.T @ ref[:3,:3])-1)*.5
            row.update(add_mm=float(add*1000),credit=max(0.,1.-10*add),
                       angle_deg=float(np.degrees(np.arccos(np.clip(cos,-1.,1.)))),
                       center_mm=float(np.linalg.norm(center)*1000),
                       lateral_center_mm=float(np.linalg.norm(center[:2])*1000),
                       signed_depth_center_mm=float(center[2]*1000))
        result[i]=row
    rows=list(result.values())
    if (len(rows)!=expected["denominator"] or sum("add_mm" in r for r in rows)!=expected["published"]
        or abs(np.mean([r["credit"] for r in rows])-expected["auc"])>1e-9
        or sum(r.get("angle_deg",0)>90 for r in rows)!=expected["over90"]):
        raise ValueError("framewise distances differ from the independently verified full-track score")
    return result


def score(cache, differences, before_scores, before_archive, after_scores, after_archive):
    changes=json.loads(differences.read_bytes())
    def index(file):
        source=json.loads(file.read_bytes())
        return source["candidate"],{"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r for r in source["rows"]}
    prev,a=index(before_scores)
    new,b=index(after_scores)
    if (prev,new)!=(changes["parent"],changes["candidate"]):
        raise ValueError("unexpected worker revisions")
    cases={}
    for suffix,folder in COHORTS.items():
        root=DEV/"dex-development"
        receipt=root/("local-dex-pairs-e88bf9c"+suffix)/"archived-native-accuracy.json"
        original=root/json.loads(receipt.read_bytes())["native_receipt"]/"rows.json"
        for row in json.loads(original.read_bytes()):
            key="{subject}/{session}/{camera}/{target}.json.gz".format_map(row)
            if key in cases:
                raise ValueError("duplicate track")
            cases[key]=(folder,row)
    meshes={}
    out=[]
    with tarfile.open(before_archive) as old,tarfile.open(after_archive) as trial:
        for item in changes["rows"]:
            name=item["stream"]
            if not any(item[k] for k in ("added","altered","lost")):
                continue
            packets=[]
            for archive,row in ((old,a[name]),(trial,b[name])):
                data=archive.extractfile(name).read()
                if hashlib.sha256(data).hexdigest()!=row["sha256"]:
                    raise ValueError("scored matrices differ from the compared archive")
                packets.append(json.loads(gzip.decompress(data)))
            folder,c=cases[name]
            if any(v["decoded_inputs_sha256"]!=c["observation_sha256"] for v in packets):
                raise ValueError("decoded observations differed")
            truth,mesh=scoring_data(cache,folder,c["subject"],c["session"],c["camera"],c["target"],
                                    packets[0]["frames"],c,meshes)
            errors=[]
            for raw,row in zip(packets,(a[name],b[name]),strict=True):
                poses=[polar_so3(p) for p in raw["poses"]]
                errors.append(dex_frames(poses,truth,mesh,row["candidate"]))
            for kind in ("added","altered","lost"):
                for i in item[kind]:
                    p,q=(e.get(i) for e in errors)
                    out.append(dict(stream=name,frame=i,kind=kind,parent=p,trial=q))
    counts={}
    for kind in ("added","altered","lost"):
        rows=[r for r in out if r["kind"]==kind]
        if len(rows)!=changes["frame_totals"][kind]:
            raise ValueError("missing changed observation")
        scored=[r for r in rows if r["parent"] is not None and r["trial"] is not None]
        delta=[r["parent"]["add_mm"]-r["trial"]["add_mm"] for r in scored
               if "add_mm" in r["parent"] and "add_mm" in r["trial"]]
        counts[kind]=dict(positions=len(rows),scored=len(scored),
                         lower_add=sum(v>0 for v in delta),higher_add=sum(v<0 for v in delta),
                         median_add_improvement_mm=float(np.median(delta)) if delta else None,
                         worst_add_improvement_mm=min(delta,default=None))
    return dict(parent=prev,trial=new,changes=out,summary=counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cache","differences","before_scores","before_archive","after_scores","after_archive"):
        p.add_argument(k,type=Path)
    print(json.dumps(score(**vars(p.parse_args())),indent=2,allow_nan=False))
