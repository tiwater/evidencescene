"""Independently score every added, altered or lost pose on the opened grasped-object panel."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from decompose import DEV, frame_errors
sys.path.insert(0,str(DEV/"depth-intervention"))
from score_transfer import scoring_data
from transfer_reentry import COHORTS
from qualify import polar_so3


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
                errors.append({r["frame"]:r for r in frame_errors(poses,truth,mesh,row["candidate"])})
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
