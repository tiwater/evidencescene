"""Independently score every recovered pose and relative metric edge on an opened grasped target."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data
from score_transfer import full_score
from source_gauge import errors

HERE = Path(__file__).resolve().parent


def run(cache, artifact):
    nominal = HERE/"published-gauge-probe"
    initial = json.loads((nominal/"scores.json").read_bytes())
    prior = json.loads(gzip.decompress((nominal/"trial.json.gz").read_bytes()))
    x = json.loads(gzip.decompress(artifact.read_bytes()))
    if x["prior_sha256"] != initial["sha256"] or x["archive_sha256"] != prior["archive_sha256"]:
        raise ValueError("prior or public inputs differ")
    subject,scene,camera,target = initial["stream"].split("/")
    target = int(target.split(".")[0])
    cases = []
    dev = DEV/"dex-development"
    for suffix,folder in COHORTS.items():
        lock = json.loads((dev/("local-dex-pairs-e88bf9c"+suffix)/"archived-native-accuracy.json").read_bytes())
        cases.extend((folder,r) for r in json.loads((dev/lock["native_receipt"]/"rows.json").read_bytes()) if
                     (r["subject"],r["session"],r["camera"],r["target"])==(subject,scene,camera,target))
    (folder,row), = cases
    truth,mesh = scoring_data(cache,folder,subject,scene,camera,target,prior["frames"],row,{})
    before = full_score(prior["poses"],truth,mesh)
    after = full_score(x["poses"],truth,mesh)
    if before != initial["metrics"]["verified"]:
        raise ValueError("prior scoring changed")
    differences = [i for i,(p,q) in enumerate(zip(prior["poses"],x["poses"],strict=True)) if p!=q]
    if differences != [r["frame"] for r in x["additions"]] or any(prior["poses"][i] is not None for i in differences):
        raise ValueError("changed existing pose or missed addition")
    frames = dex_frames([polar_so3(p) for p in x["poses"]],truth,mesh,after)
    edges = []
    for e in x["edges"]:
        i,j = e["target"], e["source"]
        if truth[i] is not None and truth[j] is not None:
            edges.append(dict(source=j,target=i,**errors(np.asarray(e["motion"]) @ truth[j],truth[i],mesh)))
    return dict(artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),before=before,after=after,
                native=initial["native"],added=[frames[i] for i in differences if i in frames],scored_edges=edges)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","artifact"):
        p.add_argument(name,type=Path)
    print(json.dumps(run(**vars(p.parse_args())),indent=2,allow_nan=False))
