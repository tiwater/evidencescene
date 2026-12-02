"""Score frozen foreground correspondence proposals against the original independent annotations."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import yaml

from analyze_dex_paired_coverage import pose_geometry, summarize_geometry
from audit_development_poses import independent_score
from cache_dex_s0 import digest
from publication_comparison import publication_comparison
from qualify import polar_so3
from score_dex_pair import MODELS


def evaluate(data,sdk,native,trial):
    def key(row):
        return tuple(row[k] for k in ("subject","session","camera","target"))
    sdk_rows={key(r):r for r in json.loads((sdk/"summary.json").read_bytes())["rows"]}
    native_rows={key(r):r for r in json.loads((native/"rows.json").read_bytes())}
    trial_rows={key(r):r for r in json.loads(trial.read_bytes())}
    if not sdk_rows.keys()==trial_rows.keys()==native_rows.keys():
        raise ValueError("incorrect trial roster")
    changes={name:[] for name in ("single","agreed")}
    parts={name:[] for name in ("baseline",*changes)}
    groups=set()
    with tarfile.open(sdk/"candidate-tracks.tar.gz") as packed:
        for clip in json.loads((data/"plan.json").read_bytes()):
            sub,act,cam=(clip[k] for k in ("subject","session","camera"))
            groups.add((sub,act))
            path=data/"data"/sub/(act+".tar")
            shard=digest(path)
            with tarfile.open(path) as tar:
                meta=yaml.safe_load(tar.extractfile("meta.yml"))
                labels=[]
                for i in range(clip["frames"]):
                    with np.load(io.BytesIO(tar.extractfile(f"{cam}/labels_{i:06d}.npz").read()),allow_pickle=False) as f:
                        labels.append(f["pose_y"])
            for slot,obj in enumerate(clip["objects"]):
                k=(sub,act,cam,obj)
                s=sdk_rows.pop(k);n=native_rows[k]
                if n["action_sha256"]!=shard or meta["ycb_ids"][slot]!=obj:
                    raise ValueError("original action changed")
                if n["status"]!="scored":continue
                raw=packed.extractfile(f"{sub}/{act}/{cam}/{obj}.json.gz").read()
                if hashlib.sha256(raw).hexdigest()!=s["candidate"]["trajectory_sha256"]:raise ValueError(k)
                prior=json.loads(gzip.decompress(raw))["poses"]
                reference=[np.vstack((a[slot],[0,0,0,1])) if a[slot].any() else None for a in labels]
                mesh=data/"models"/MODELS[obj-1]/"points.xyz"
                if digest(mesh)!=n["model_sha256"]:raise ValueError(mesh)
                vertices=np.loadtxt(mesh)
                center=np.r_[vertices.mean(0),1];axis=np.linalg.eigh(np.cov(vertices.T))[1][:,-1]
                for name in parts:
                    poses=prior.copy()
                    if name!="baseline":
                        for gap in trial_rows[k]["gaps"]:
                            i=gap["frame"];p=gap[name]
                            if poses[i] is not None:raise ValueError("overwrote initial trajectory")
                            if p is None:continue
                            poses[i]=p
                            if reference[i] is None:continue
                            gauge=np.linalg.solve(polar_so3(poses[0]),polar_so3(reference[0]))
                            predicted=polar_so3(p)@gauge
                            delta=predicted[:3]-reference[i][:3]
                            add=1000*np.linalg.norm(vertices@delta[:,:3].T+delta[:,3],axis=1).mean()
                            geom=pose_geometry(predicted,reference[i],center,axis)
                            changes[name].append(dict(subject=sub,session=act,camera=cam,target=obj,frame=i,
                                                      centroid_mm=geom[0],rotation_deg=geom[1],axis_deg=geom[2],add_mm=add))
                    score=independent_score(poses,reference,vertices)
                    if name=="baseline" and any(abs(score[m]-s["candidate"][m])>1e-8 for m in score):
                        raise ValueError("could not reproduce original scores")
                    parts[name].append((sub,act,n["bundletrack"],score))
    if sdk_rows:raise ValueError("unvisited SDK rows")
    return dict(trial_sha256=digest(trial),comparison={n:publication_comparison(v,groups) for n,v in parts.items()},
                changes=changes,change_geometry={n:summarize_geometry([(r["centroid_mm"],r["rotation_deg"],r["axis_deg"])
                                                    for r in rows]) for n,rows in changes.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","sdk","native","trial","output"):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(evaluate(a.data,a.sdk,a.native,a.trial),indent=2)+"\n")
