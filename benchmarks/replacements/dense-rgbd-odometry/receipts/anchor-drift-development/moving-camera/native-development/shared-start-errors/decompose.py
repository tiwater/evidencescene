"""Attribute the shared-start AUC difference to coverage and errors on jointly returned poses."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[2]
BENCH = DEV.parents[1]
sys.path.insert(0,str(DEV/"development-error-components"))
from measure import frame_errors
sys.path.insert(0,str(BENCH))
from score_ycbm_common_start import read_meshes, read_references


def decompose(cache, meshes):
    cohort = HERE.parents[1]/"first-metric-link/sparse-scene"
    panel = json.loads((cohort/"native-ten.json").read_bytes())
    admitted = [r for r in panel["tracks"] if r.get("common")]
    if len(admitted)!=59 or len({r["scene"] for r in admitted})!=10:
        raise ValueError("unexpected opened cohort")
    models = read_meshes(meshes,{r["object"] for r in admitted})
    frames, metrics = [], []
    for scene in sorted({r["scene"] for r in admitted}):
        sdk_archive = cohort/"ten"/scene/"trajectories.tar.gz"
        native_archive = DEV/"matched-t4/integrated-all-open"/scene/"control-tracks.tar.gz"
        truth_dir, = [cache/(tag+"-transfer")/"data/truth"/scene for tag in
                      ("link","metric","rotation","prior","spatial") if (cache/(tag+"-transfer")/"data/truth"/scene).is_dir()]
        truth = read_references(truth_dir,len(list(truth_dir.glob("[0-9]*.json"))))
        with tarfile.open(sdk_archive) as sdk, tarfile.open(native_archive) as native:
            for row in (r for r in admitted if r["scene"]==scene):
                name = row["object"]
                start = row["shared_anchor"]
                mesh,digest = models[name]
                if digest!=row["model_sha256"]:
                    raise ValueError("scoring vertices differ")
                streams = {}
                for arm,arch,path in (("candidate",sdk,f"candidate/{scene}/{name}.json.gz"),
                                      ("control",native,name+".json.gz")):
                    packet = arch.extractfile(path).read()
                    if hashlib.sha256(packet).hexdigest()!=row[arm+"_sha256"]:
                        raise ValueError("different registered trajectory")
                    stream=json.loads(gzip.decompress(packet))
                    if stream["decoded_inputs_sha256"]!=row["decoded_inputs_sha256"]:
                        raise ValueError("input identity differs")
                    streams[arm]=frame_errors(stream["poses"][start:],truth[name][start:],mesh,row["common"][arm])
                a,b=streams["candidate"],streams["control"]
                pieces={"joint":[],"sdk_only":[],"native_only":[],"both_missing":[]}
                pairs=[]
                for x,y in zip(a,b,strict=True):
                    if x["frame"]!=y["frame"]:
                        raise ValueError("different observation index")
                    visible=("add_mm" in x,"add_mm" in y)
                    part={(True,True):"joint",(True,False):"sdk_only",(False,True):"native_only",
                          (False,False):"both_missing"}[visible]
                    pieces[part].append(x["credit"]-y["credit"])
                    if part=="joint":
                        pairs.append((x,y))
                    frames.append(dict(scene=scene,object=name,frame=x["frame"]+start,
                                       sdk=x,native=y,category=part))
                sums={k:sum(v)/len(a) for k,v in pieces.items()}
                total=sum(sums.values())
                if abs(total-(row["common"]["candidate"]["auc"]-row["common"]["control"]["auc"]))>1e-9:
                    raise ValueError("conditional credits no longer recover the published score")
                medians={key:{arm:float(np.median([v[i][key] for v in pairs])) for i,arm in enumerate(("sdk","native"))}
                         for key in ("add_mm","center_mm","signed_depth_center_mm","lateral_center_mm","angle_deg")}
                metrics.append(dict(scene=scene,object=name,anchor=start,labeled=len(a),auc_gain=total,
                                    counts={k:len(v) for k,v in pieces.items()},contributions=sums,paired_medians=medians))
    return frames,metrics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","models","output"):
        p.add_argument(key,type=Path)
    opts=p.parse_args()
    frames,metrics=decompose(opts.cache,opts.models)
    (opts.output/"frames.json.gz").write_bytes(gzip.compress(json.dumps(frames,allow_nan=False).encode(),mtime=0))
    (opts.output/"tracks.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
