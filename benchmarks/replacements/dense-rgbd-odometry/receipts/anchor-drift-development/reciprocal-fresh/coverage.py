"""Attribute each failure-inclusive DexYCB coverage loss to the available public observation."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
import sys

from run import BENCH, HERE, output_name
sys.path.insert(0,str(HERE.parent/"depth-intervention"))
from score_transfer import scoring_data
from replay_dex_observations import decode
from cache_dex_s0 import digest


def capture(work):
    roster=json.loads((HERE/"roster.json").read_bytes())
    rows=[]
    for spec in roster["targets"]:
        name=output_name(spec)
        trajectory=work/"trajectories/889d891"/name
        raw=json.loads(gzip.decompress(trajectory.read_bytes()))
        path=work/"inputs"/spec["filename"]
        if digest(path)!=raw["archive_sha256"] or raw["archive_sha256"]!=spec["archive_sha256"]:
            raise ValueError("different observations")
        views=[]
        with ZipFile(path) as packet:
            for i,pose in enumerate(raw["poses"]):
                mask=decode(packet,f"seg/{i:06d}.png",-1)==spec["target"]
                depth=decode(packet,f"depth/{i:06d}.png",-1)
                views.append(dict(frame=i,mask=int(mask.sum()),measured=int((mask & (depth>0)).sum()),issued=pose is not None))
        rows.append(dict(stream=str(name),trajectory_sha256=digest(trajectory),frames=views))
    return rows


def evaluate(work, observations):
    roster=json.loads((HERE/"roster.json").read_bytes())
    ref={r["stream"]:r for r in json.loads((HERE/"verified.json").read_bytes())["rows"]}
    obs={r["stream"]:r for r in json.loads(gzip.decompress(observations.read_bytes()))}
    rows=[]
    meshes={}
    total=Counter()
    for spec in roster["targets"]:
        name=str(output_name(spec))
        record=obs[name]
        if record["trajectory_sha256"]!=ref[name]["sha256"][1]:
            raise ValueError("different verified trajectory")
        frames=record["frames"]
        truth,_=scoring_data(work.parent,work.name,spec["subject"],spec["session"],spec["camera"],spec["target"],len(frames),spec,meshes)
        eligible=[i for i,gt in enumerate(truth) if i>0 and gt is not None]
        published=[i for i in eligible if frames[i]["issued"] and frames[0]["issued"]]
        if (len(eligible),len(published))!=(ref[name]["candidate"]["denominator"],ref[name]["candidate"]["published"]):
            raise ValueError("coverage reconstruction failed")
        missing=[]
        for i in eligible:
            if i in published:
                continue
            f=frames[i]
            reason="absent_silhouette" if not f["mask"] else ("silhouette_without_native_depth" if not f["measured"] else "native_target_depth")
            missing.append(dict(**f,observation=reason))
            total[reason]+=1
        first=lambda predicate: next((f["frame"] for f in frames if predicate(f)),None)
        rows.append(dict(stream=name,frame_zero=frames[0],first_silhouette=first(lambda f:f["mask"]),
                         first_native_depth=first(lambda f:f["measured"]),first_issued=first(lambda f:f["issued"]),
                         labeled=len(eligible),published=len(published),missing=missing))
    return dict(totals=total,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--score",type=Path)
    a=p.parse_args()
    print(json.dumps(capture(a.work) if a.score is None else evaluate(a.work,a.score),allow_nan=False))
