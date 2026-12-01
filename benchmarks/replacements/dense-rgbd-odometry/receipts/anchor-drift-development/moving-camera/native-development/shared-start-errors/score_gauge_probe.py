"""Check the registered source-integrity replay on the opened track with inherited pose error."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data
from score_transfer import full_score
from audit_local_sdk_identity import expected_sources

HERE=Path(__file__).resolve().parent
BENCH=HERE.parents[4]


def evaluate(cache, folder, stream, revision, staged_sdk):
    rows={}
    for arm,base,scores,archive in (
        ("continuous",HERE/"continuous-dex","all.json","all-trajectories.tar.gz"),
        ("challenger",HERE/"dex-grasped","grasped.json","grasped-trajectories.tar.gz")):
        r,=[r for r in json.loads((base/scores).read_bytes())["rows"] if
            "{subject}/{recording}/{camera}/{target}.json.gz".format_map(r)==stream]
        with tarfile.open(base/archive) as t:
            blob=t.extractfile(stream).read()
        if hashlib.sha256(blob).hexdigest()!=r["sha256"]:
            raise ValueError("prior trajectory changed")
        rows[arm]=json.loads(gzip.decompress(blob)),r["candidate"]
    trial=(folder/"trial.json.gz").read_bytes()
    x=json.loads(gzip.decompress(trial))
    repo=BENCH.parents[2]
    rev=subprocess.check_output(["git","-C",str(repo),"rev-parse",revision],text=True).strip()
    harness=staged_sdk/BENCH.relative_to(repo)/"replay_dex_observations.py"
    if x["implementation"]["python_sources"]!=expected_sources(repo,rev,harness):
        raise ValueError("probe did not use the expected registered revision")
    for p,_ in rows.values():
        if any(x[k]!=p[k] for k in ("host_boot_sha256","gpu","archive_sha256","decoded_inputs_sha256","frames","target")):
            raise ValueError("pilot/input pairing differs")
    subject,scene,cam,target=stream.split("/")
    meta=[]
    for suffix,data in COHORTS.items():
        path=DEV/"dex-development"/("local-dex-pairs-e88bf9c"+suffix)/"archived-native-accuracy.json"
        root=DEV/"dex-development"/json.loads(path.read_bytes())["native_receipt"]
        meta.extend((data,r) for r in json.loads((root/"rows.json").read_bytes()) if
                    "{subject}/{session}/{camera}/{target}.json.gz".format_map(r)==stream)
    (data,r),=meta
    truth,mesh=scoring_data(cache,data,subject,scene,cam,r["target"],x["frames"],r,{})
    new_score=full_score(x["poses"],truth,mesh)
    rows["verified"]=x,new_score
    metrics={}; frames={}
    for arm,(raw,score) in rows.items():
        metrics[arm]=score
        frames[arm]=dex_frames([polar_so3(p) for p in raw["poses"]],truth,mesh,score)
    differences=[i for i in range(x["frames"]) if len({json.dumps(raw["poses"][i]) for raw,_ in rows.values()})>1]
    return dict(stream=stream,revision=rev,sha256=hashlib.sha256(trial).hexdigest(),metrics=metrics,
                native=r["bundletrack"],changed_frames=[dict(frame=i,**{arm:records.get(i) for arm,records in frames.items()})
                                                      for i in differences],
                kept_corrections=[v["frame"] for v in x.get("pose_checks",[]) if
                                  (v.get("temporal") or {}).get("method")=="primary_challenged_by_two_measured_surfaces"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("stream")
    p.add_argument("--revision", required=True)
    p.add_argument("--staged-sdk", required=True, type=Path)
    print(json.dumps(evaluate(**vars(p.parse_args())),indent=2,allow_nan=False))
