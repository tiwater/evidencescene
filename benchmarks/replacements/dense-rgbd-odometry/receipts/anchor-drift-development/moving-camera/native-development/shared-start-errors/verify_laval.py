"""Verify three retained Laval tracks against Vicon and compare every pose to the clean SDK."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from audit_development_poses import default_paths, load_laval_reference, sample_mesh_surface_points, verify


def compare(suite):
    prior=HERE.parents[2]/"sdk-fe78c52-28"
    paths=default_paths()
    result={}
    for scene in ("clock-hard","clock-full","cookiejar"):
        new,old=suite/scene,prior/scene
        score=json.loads((new/"score.json").read_bytes())
        old_score=json.loads((old/"score.json").read_bytes())
        n=score["candidate"]["denominator"]+1
        refs,mesh=load_laval_reference(paths["laval_root"]/scene,n)
        points=sample_mesh_surface_points(mesh,num_samples=100_000,seed=17)
        native=paths["run_cache"]/"composed-native/laval-sam2"/scene/"results.json"
        checked=verify(new,refs,points,native,True)
        sequences=[]
        for source in (new,old):
            data=(source/"poses.json.gz").read_bytes()
            sequences.append(json.loads(gzip.decompress(data)))
        if any(score[k]!=old_score[k] for k in ("baseline_sha256","decoded_inputs_sha256","model_sha256")):
            raise ValueError("different Laval inputs, native output or mesh")
        def bits(pose):
            return None if pose is None else np.asarray(pose,'<f8').tobytes()
        changed=[i for i,(a,b) in enumerate(zip(*sequences,strict=True)) if bits(a)!=bits(b)]
        result[scene]=dict(scored=checked,frames=n,changes_from_clean=changed,
                           prior_update_p50_ms=old_score["candidate"]["update_p50_ms"],
                           trial_update_p50_ms=score["candidate"]["update_p50_ms"],
                           prior_update_p95_ms=old_score["candidate"]["update_p95_ms"],
                           trial_update_p95_ms=score["candidate"]["update_p95_ms"],
                           candidate_sha256=hashlib.sha256((new/"poses.json.gz").read_bytes()).hexdigest(),
                           reference="Laval Vicon", native_sha256=score["baseline_sha256"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite",type=Path)
    print(json.dumps(compare(**vars(p.parse_args())),indent=2,allow_nan=False))
