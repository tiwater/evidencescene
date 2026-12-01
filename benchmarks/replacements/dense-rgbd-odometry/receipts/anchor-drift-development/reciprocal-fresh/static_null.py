"""Compare tracking to the initial pose on exactly the same SDK-issued frames."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

from run import HERE, output_name
sys.path.insert(0,str(HERE.parent/"moving-camera/native-development/shared-start-errors"))
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from score_metric_challenges import HERE as ERRORS, catalog_inputs
from score_transfer import full_score, publication_comparison


def run(cache):
    fresh=cache/"dex-reciprocal-foreground-transfer"
    roster=json.loads((HERE/"roster.json").read_bytes())["targets"]
    verified={r["stream"]:r for r in json.loads((HERE/"verified.json").read_bytes())["rows"]}
    coverage={r["stream"]:r for r in json.loads(gzip.decompress((HERE/"coverage.json.gz").read_bytes()))["rows"]}
    rows=[]
    meshes={}
    def compare(group,key,blob,digest,expected,folder,spec,grasped,gaps):
        if hashlib.sha256(blob).hexdigest()!=digest:
            raise ValueError("trajectory digest mismatch")
        raw=json.loads(gzip.decompress(blob))
        subject,session,camera,target=key
        truth,mesh=scoring_data(cache,folder,subject,session,camera,target,raw["frames"],spec,meshes)
        poses=raw["poses"]
        prior=[poses[0] if p is not None else None for p in poses]
        sdk,stationary=[full_score(s,truth,mesh) for s in (poses,prior)]
        if sdk!=expected or any(sdk[k]!=stationary[k] for k in ("denominator","published")):
            raise ValueError("null output mask or baseline score differs")
        gap_errors=[]
        if gaps:
            public=[dict(f) for f in coverage["/".join([subject,session,camera,str(target)+".json.gz"])]["missing"]
                    if f["measured"] and poses[0] is not None]
            union=prior.copy()
            for f in public:
                union[f["frame"]]=poses[0]
            summary=full_score(union,truth,mesh)
            errors=dex_frames([polar_so3(p) for p in union],truth,mesh,summary)
            gap_errors=[errors[f["frame"]] for f in public]
        rows.append(dict(group=group,subject=subject,session=session,camera=camera,target=target,grasped=grasped,
                         sdk=sdk,stationary=stationary,auc_delta=sdk["auc"]-stationary["auc"],gap_errors=gap_errors))
    for spec in roster:
        name=output_name(spec)
        v=verified[str(name)]
        compare("fresh",tuple(spec[k] for k in ("subject","session","camera","target")),
                (fresh/"trajectories/889d891"/name).read_bytes(),v["sha256"][1],v["candidate"],
                fresh.name,spec,spec["grasped"],True)
    panel=ERRORS/"reciprocal-guarded-grasped"
    known=json.loads((panel/"grasped.json").read_bytes())["rows"]
    catalog=catalog_inputs()
    with tarfile.open(panel/"grasped-trajectories.tar.gz") as archive:
        for r in known:
            key=tuple(r[k] for k in ("subject","recording","camera","target"))
            name="{subject}/{recording}/{camera}/{target}.json.gz".format_map(r)
            folder,spec=catalog[key]
            compare("opened_grasped",key,archive.extractfile(name).read(),r["sha256"],r["candidate"],folder,spec,True,False)
    if len(rows)!=78:
        raise ValueError("incomplete enrollment")
    blocks={}
    for label,subset in (("fresh_all",[r for r in rows if r["group"]=="fresh"]),
                         ("fresh_grasped",[r for r in rows if r["group"]=="fresh" and r["grasped"]]),
                         ("fresh_other",[r for r in rows if r["group"]=="fresh" and not r["grasped"]]),
                         ("opened_grasped",[r for r in rows if r["group"]=="opened_grasped"])):
        blocks[label]=publication_comparison(((r["subject"],r["session"],r["stationary"],r["sdk"]) for r in subset),
                                            {(r["subject"],r["session"]) for r in subset})
    return dict(rows=rows,tracker_minus_stationary=blocks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    print(json.dumps(run(p.parse_args().cache),allow_nan=False))
