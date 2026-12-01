"""Determine whether appearance matches and sensor ranges agree with the annotated camera motion."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"first-metric-link"))
from check_alignment import observation_source
from measure_links import reference


def pix(points, k):
    uv = points @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return uv[:,:2] / uv[:,2:]


def run(cache, correspondences, scene, target):
    data, _, k, _ = observation_source(cache, scene, target)
    folder = data/"truth"/scene
    rows = json.loads(gzip.decompress(correspondences.read_bytes()))
    names = [r["class"] for r in json.loads((folder/"000000.json").read_bytes())["objects"]]
    truth = {(name, i):reference(folder,i,name) for name in names for i in {r[key] for r in rows for key in ("frame","source")}}
    results = []
    for row in rows:
        i, j = row["frame"], row["source"]
        motion = truth[target,j] @ np.linalg.inv(truth[target,i])
        # A different rigid object supplies an independent camera-motion reference if static in the scene.
        disagreement = []
        for name in names:
            if name == target or truth[name,j] is None or truth[name,i] is None:
                continue
            other = truth[name,j] @ np.linalg.inv(truth[name,i])
            disagreement.append(dict(name=name, translation_mm=float(np.linalg.norm(motion[:3,3]-other[:3,3])*1000),
                angle_deg=float(np.rad2deg(np.arccos(np.clip((np.trace(motion[:3,:3].T @ other[:3,:3])-1)*.5,-1,1))))))
        cur, old = [np.array(row[x]) for x in ("current_uv","source_uv")]
        now_z, old_z = [np.asarray(row[x])*.001 for x in ("current_z_mm","source_z_mm")]
        inv_k = np.linalg.inv(k)
        now_rays = np.column_stack((cur,np.ones(len(cur)))) @ inv_k.T
        old_rays = np.column_stack((old,np.ones(len(old)))) @ inv_k.T
        r, t = motion[:3,:3], motion[:3,3]
        cross = np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
        line = now_rays @ (inv_k.T @ cross @ r).T
        dist = abs(np.sum(np.column_stack((old,np.ones(len(old))))*line,axis=1)) / np.maximum(np.linalg.norm(line[:,:2],axis=1),1e-12)
        current_projection = pix((now_rays*now_z[:,None]) @ r.T+t, k)
        source_projection = pix((old_rays*old_z[:,None]-t) @ r, k)
        def measure(known, projected, observed):
            errors = np.linalg.norm(projected[known]-observed[known],axis=1)
            return dict(n=len(errors), median_px=float(np.median(errors)) if len(errors) else None,
                        inliers=int((errors<2).sum()))
        results.append(dict(frame=i, source=j, other_objects=disagreement, pairs=len(dist),
            epipolar_inliers=int((dist<2).sum()), epipolar_median_px=float(np.median(dist)),
            current_to_source=measure(now_z>0,current_projection,old),
            source_to_current=measure(old_z>0,source_projection,cur)))
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","correspondences"):
        p.add_argument(key,type=Path)
    p.add_argument("scene")
    p.add_argument("target")
    print(json.dumps(run(**vars(p.parse_args())),allow_nan=False))
