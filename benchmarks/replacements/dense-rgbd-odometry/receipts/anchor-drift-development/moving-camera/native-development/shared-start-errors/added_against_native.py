"""Score native BundleTrack at every pose newly supplied by the streaming SDK in the opened panel."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data
from score_transfer import full_score


def score(cache, additions):
    summaries = {}
    meshes = {}
    scores = []
    for suffix,folder in COHORTS.items():
        dev=DEV/"dex-development"
        lock=json.loads((dev/("local-dex-pairs-e88bf9c"+suffix)/"archived-native-accuracy.json").read_bytes())
        native=dev/lock["native_receipt"]
        with tarfile.open(native/"paired-tracks.tar.gz") as source:
            for row in json.loads((native/"rows.json").read_bytes()):
                stream="{subject}/{session}/{camera}/{target}.json.gz".format_map(row)
                if stream not in additions:
                    continue
                name="results/control/{subject}--{session}--{camera}/{target}.json.gz".format_map(row)
                blob=source.extractfile(name).read()
                if hashlib.sha256(blob).hexdigest()!=row["trajectory_sha256"]["bundletrack"]:
                    raise ValueError("different native matrices")
                raw=json.loads(gzip.decompress(blob))
                if raw["decoded_inputs_sha256"]!=row["observation_sha256"]:
                    raise ValueError("different decoded inputs")
                truth,mesh=scoring_data(cache,folder,row["subject"],row["session"],row["camera"],row["target"],
                                        raw["frames"],row,meshes)
                expected=full_score(raw["poses"],truth,mesh)
                if any(abs(value-expected[k])>1.e-8 for k,value in row["bundletrack"].items()):
                    raise ValueError("native full score differs")
                native_frames=dex_frames([polar_so3(p) for p in raw["poses"]],truth,mesh,expected)
                for sdk in additions[stream]:
                    idx=sdk["frame"]
                    if idx not in native_frames:
                        raise ValueError("unmatched annotated frame")
                    scores.append(dict(stream=stream,frame=idx,native=native_frames[idx],candidate=sdk))
                summaries[stream]=expected
    if set(summaries)!=set(additions):
        raise ValueError("incomplete native matching")
    common=[x for x in scores if "add_mm" in x["native"]]
    add=[x["candidate"]["add_mm"] for x in scores]
    difference=[x["native"]["add_mm"]-x["candidate"]["add_mm"] for x in common]
    return dict(added_labeled=len(scores),native_published_on_additions=len(common),
                sdk_lower_add_on_shared=sum(d>0 for d in difference),
                sdk_added_add_mm_quantiles=np.percentile(add,[0,50,95,100]).tolist() if add else None,
                native_minus_sdk_shared_mm_quantiles=np.percentile(difference,[0,50,95,100]).tolist() if common else None,
                full_native_scores=summaries,frames=scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("changes",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    x=json.loads(args.changes.read_bytes())
    additions={}
    if args.pilot:
        additions["20200813-subject-02/20200813_154808/836212060125/17.json.gz"]=x["added"]
    else:
        for r in x["changes"]:
            if r["kind"]=="added" and r["trial"] is not None and "add_mm" in r["trial"]:
                additions.setdefault(r["stream"],[]).append(r["trial"])
    print(json.dumps(score(args.cache,additions),indent=2,allow_nan=False))
