"""Characterize native-only and candidate-only frames using the entire opened grasped panel."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data
from score_transfer import full_score


def read(archive, name, digest):
    blob=archive.extractfile(name).read()
    if hashlib.sha256(blob).hexdigest()!=digest:
        raise ValueError("different scored trajectory")
    return json.loads(gzip.decompress(blob))


def profile(cache, panel):
    tested=json.loads((panel/"grasped.json").read_bytes())
    meta={"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r for r in tested["rows"]}
    meshes,stats={},[]
    tails={arm:[] for arm in ("candidate","native_t4")}
    with tarfile.open(panel/"grasped-trajectories.tar.gz") as sdks:
        for suffix,data in COHORTS.items():
            dev=DEV/"dex-development"
            lock=json.loads((dev/("local-dex-pairs-e88bf9c"+suffix)/"archived-native-accuracy.json").read_bytes())
            folder=dev/lock["native_receipt"]
            with tarfile.open(folder/"paired-tracks.tar.gz") as ctrls:
                for r in json.loads((folder/"rows.json").read_bytes()):
                    member="{subject}/{session}/{camera}/{target}.json.gz".format_map(r)
                    if member not in meta:
                        continue
                    new=meta[member]
                    sdk=read(sdks,member,new["sha256"])
                    native=read(ctrls,"results/control/{subject}--{session}--{camera}/{target}.json.gz".format_map(r),
                                r["trajectory_sha256"]["bundletrack"])
                    if sdk["decoded_inputs_sha256"]!=native["decoded_inputs_sha256"]:
                        raise ValueError("different inputs")
                    truth,mesh=scoring_data(cache,data,r["subject"],r["session"],r["camera"],r["target"],sdk["frames"],r,meshes)
                    by_arm={}
                    for arm,raw in (("candidate",sdk),("native_t4",native)):
                        scores=full_score(raw["poses"],truth,mesh)
                        if any(abs(scores[k]-new[arm][k])>1e-8 for k in ("auc","published","denominator","over90")):
                            raise ValueError("different per-target score")
                        by_arm[arm]=dex_frames([polar_so3(p) for p in raw["poses"]],truth,mesh,scores)
                    for arm,frames in by_arm.items():
                        tails[arm].extend(dict(stream=member,**r) for r in frames.values() if r.get("add_mm",0)>=100)
                    gap={"candidate_only":[],"native_only":[],"both_missing":[]}
                    for i,a in by_arm["candidate"].items():
                        b=by_arm["native_t4"][i]
                        if "add_mm" in a and "add_mm" in b:
                            continue
                        if "add_mm" in a:
                            gap["candidate_only"].append(a)
                        elif "add_mm" in b:
                            gap["native_only"].append(b)
                        else:
                            gap["both_missing"].append(dict(frame=i))
                    stats.append(dict(stream=member,**gap))
    if len(stats)!=48:
        raise ValueError("incomplete roster")
    result={}
    for key in ("candidate_only","native_only","both_missing"):
        frames=[f for r in stats for f in r[key]]
        add=[f["add_mm"] for f in frames if "add_mm" in f]
        result[key]=dict(frames=len(frames),tracks=sum(bool(r[key]) for r in stats),
                         add_mm_quantiles=np.percentile(add,[0,50,95,100]).tolist() if add else None,
                         zero_auc_credit=sum(x>=100 for x in add),over90=sum(f.get("angle_deg",0)>90 for f in frames))
    return dict(revision=tested["candidate"],summary=result,tracks=stats,zero_credit_issued=tails)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","panel"):
        p.add_argument(key,type=Path)
    print(json.dumps(profile(**vars(p.parse_args())),allow_nan=False))
