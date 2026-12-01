"""Test the previous primary pose against the initial measured target surface before considering expensive camera queries."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

from verify_surface_scores import HERE, alternatives, directions, observation_source, load_frame
sys.path.insert(0,str(HERE.parents[7]/"benchmarks/competitors/2026-11-21-public-suite"))
from suite_common import default_paths, open_laval_observations


def examine(frames, poses, surface_type):
    seed=None
    rows=[]
    for i,(image,pose) in enumerate(zip(frames,poses,strict=True)):
        if pose is None:
            rows.append(dict(frame=i,reason="no_primary"))
            continue
        surface=surface_type(image)
        record=dict(frame=i,surface=surface.ready,checkpoint=i%8==0)
        if seed is None:
            if surface.ready and i%8==0:
                seed=surface,np.array(pose),i,alternatives(surface)
            record["reason"]="await_seed"
        elif not surface.ready:
            record["reason"]="no_target_surface"
        else:
            first,old,j,rivals=seed
            motion=np.asarray(pose)@np.linalg.inv(old)
            tests=motion@rivals
            folds=[]
            for fold in (0,1):
                f,c,rgb=(directions(first,surface,tests,fold)+directions(surface,first,np.linalg.inv(tests),fold)).T
                scores=.3*c+.7*rgb-.4*f
                folds.append(dict(score=float(scores[0]),margin=float(scores[0]-scores[1:].max())))
            record.update(seed=j,folds=folds,reason="verified" if all(f["score"]>.5 and f["margin"]>.06 for f in folds)
                          else "unverified")
        rows.append(record)
    return rows


def run(cache):
    rel="evidencescene/tracking/_sparse_measured_surface.py"
    with tempfile.TemporaryDirectory() as folder:
        f=Path(folder)/"surface.py"
        f.write_bytes(subprocess.check_output(["git","-C",str(HERE.parents[7]),"show","27ad8b9:"+rel]))
        spec=importlib.util.spec_from_file_location("evidencescene.tracking.cpu_footprint",f)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.cp=np
    result={}
    for name in ("clock-hard","clock-full","cookiejar"):
        obs,k=open_laval_observations(default_paths()["laval_root"]/name)
        frames=(SimpleNamespace(color_rgb=f["rgb"],depth_mm=f["depth_mm"],mask=f["mask"],intrinsics=k)
                for f in (obs[i] for i in range(len(obs))))
        poses=json.loads(gzip.decompress((HERE/"laval"/name/"poses.json.gz").read_bytes()))
        result[name]=examine(frames,poses,module.SparseSurface)
    for target in ("025_mug","037_scissors"):
        xc=json.loads(gzip.decompress((HERE/target/"parent.json.gz").read_bytes()))
        _,folder,k,label=observation_source(cache,xc["scene"],target)
        frames=(load_frame(folder,i,label,k) for i in range(xc["frames"]))
        result[target]=examine(frames,xc["poses"],module.SparseSurface)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    cv2.setNumThreads(1)
    a.output.write_bytes(gzip.compress(json.dumps(run(a.cache),allow_nan=False).encode(),mtime=0))
