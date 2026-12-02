"""Rescore the two complete high-error development tracks, including all changed ordinary poses."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from changed_dex_errors import COHORTS, DEV, dex_frames, polar_so3, scoring_data
from score_transfer import full_score

HERE=Path(__file__).resolve().parent


def catalog_inputs():
    catalog={}
    for suffix,folder in COHORTS.items():
        dev=DEV/"dex-development"
        lock=json.loads((dev/("local-dex-pairs-e88bf9c"+suffix)/"archived-native-accuracy.json").read_bytes())
        for r in json.loads((dev/lock["native_receipt"]/"rows.json").read_bytes()):
            catalog[r["subject"],r["session"],r["camera"],r["target"]]=folder,r
    return catalog


def evaluate(cache, ray_segments=False):
    panel=HERE/"reciprocal-guarded-grasped"
    baseline=json.loads((panel/"grasped.json").read_bytes())
    known={r["sha256"]:r for r in baseline["rows"]}
    catalog=catalog_inputs()
    result={}
    zero=json.loads(gzip.decompress((panel/"gap-profile.json.gz").read_bytes()))["zero_credit_issued"]["candidate"]
    for root in sorted((HERE/"zero-credit-diagnostics").iterdir()):
        if not root.is_dir():
            continue
        blob=(root/"issued.json.gz").read_bytes()
        raw=json.loads(gzip.decompress(blob))
        trial=json.loads(gzip.decompress((root/"challenge.json.gz").read_bytes()))
        digest=hashlib.sha256(blob).hexdigest()
        if trial["trajectory_sha256"]!=digest:
            raise ValueError("different source trajectory")
        s=known[digest]
        folder,row=catalog[s["subject"],s["recording"],s["camera"],s["target"]]
        truth,mesh=scoring_data(cache,folder,s["subject"],s["recording"],s["camera"],s["target"],raw["frames"],row,{})
        before,after=[full_score(d["poses"],truth,mesh) for d in (raw,trial)]
        if any(abs(before[k]-s["candidate"][k])>1e-8 for k in ("auc","published","denominator","over90")):
            raise ValueError("different baseline score")
        a,b=[dex_frames([polar_so3(p) for p in d["poses"]],truth,mesh,score) for d,score in ((raw,before),(trial,after))]
        changed=[i for i,(p,q) in enumerate(zip(raw["poses"],trial["poses"],strict=True)) if p!=q]
        if changed!=[c["frame"] for c in trial["changes"]]:
            raise ValueError("changes unaccounted")
        stream="{subject}/{recording}/{camera}/{target}.json.gz".format_map(s)
        marked=[r["frame"] for r in zero if r["stream"]==stream]
        result[stream]=dict(before=before,after=after,changed=[dict(frame=i,prior=a.get(i),candidate=b.get(i)) for i in changed],
                           outlier_frames=marked,witness_counts={i:sum(e["frame"]==i and e["contradicted"] for e in trial["diagnostics"]) for i in marked})
        if ray_segments:
            rays = json.loads(gzip.decompress((root/"ray-segments.json.gz").read_bytes()))
            if rays["trajectory_sha256"] != digest or rays["matches_sha256"] != trial["matches_sha256"]:
                raise ValueError("different inputs in the depth-independent check")
            flags = {int(i): witnesses for i, witnesses in rays["flags"].items()}
            eligible = {i for i, f in a.items() if "add_mm" in f}
            true_errors = {i for i in eligible if a[i]["add_mm"] >= 100}
            if true_errors != set(marked):
                raise ValueError("outlier audit differs from independent score")
            result[stream] = dict(labeled_issued=len(eligible), true_errors=sorted(true_errors),
                                  detected=sorted(true_errors.intersection(flags)),
                                  missed=sorted(true_errors.difference(flags)),
                                  false_alarms=[a[i] for i in sorted(eligible.intersection(flags)-true_errors)],
                                  unscorable=sorted(flags.keys()-eligible),
                                  outlier_sources={i:[e["source"] for e in rays["edges"]
                                                      if e["target"]==i and min(e["fractions"])>=.8]
                                                   for i in sorted(true_errors)})
    if len(result)!=2:
        raise ValueError("missing motivating track")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("--ray-segments", action="store_true")
    print(json.dumps(evaluate(**vars(p.parse_args())),indent=2,allow_nan=False))
