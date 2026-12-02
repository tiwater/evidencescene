"""Offline only: compare measured and annotated target ranges with public RGB matches frozen."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.tracking._reciprocal_foreground_pose import metric_motion
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from measure_source_reach import choose
from prepare import render, triangles
from score_dex_pair import MODELS
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison

ARMS=("raw","correct_present","fill_rendered")


def pixels(xy,depth):
    x,y=np.rint(xy).astype(int).T
    return depth[y,x]


def reprojection(k,source,target,z,motion):
    xyz=(np.c_[source,np.ones(len(source))]@np.linalg.inv(k).T)*(.001*z[:,None])
    xyz=xyz@motion[:3,:3].T+motion[:3,3]
    uv=xyz@k.T
    valid=(z>0)&(xyz[:,2]>0)
    residual=np.linalg.norm(uv[:,:2]/np.maximum(uv[:,2:],1.e-6)-target,axis=1)
    return dict(usable=int(valid.sum()),within_tolerance=int(((residual<2.5)&valid).sum()))


def score(cache,work,out):
    manifest=json.loads((work/"manifest.json").read_bytes())
    captures={r["stream"]:r for r in manifest}
    original=HERE/"continuity-grasped"
    shipped=HERE/"reciprocal-guarded-grasped"
    prior=HERE/"expanded-source-grasped"
    registered=json.loads((prior/"scores.json").read_bytes())["rows"]
    catalog=catalog_inputs()
    meshes={}
    rows=[]
    details=[]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    def unpack(archive,name,sha):
        b=archive.extractfile(name).read()
        if hashlib.sha256(b).hexdigest()!=sha:
            raise ValueError("trajectory differs")
        return json.loads(gzip.decompress(b))
    with tarfile.open(prior/"decisions.tar.gz") as frozen,tarfile.open(original/"grasped-trajectories.tar.gz") as roots,tarfile.open(shipped/"grasped-trajectories.tar.gz") as outputs:
        for row in registered:
            name=row["stream"]
            measured=unpack(frozen,name,row["sha256"])
            root=unpack(roots,name,measured["ordinary_sha256"])
            current=unpack(outputs,name,measured["parent_sha256"])
            subject,session,camera,filename=name.split("/")
            target=int(filename.split(".")[0])
            key=subject,session,camera,target
            folder,spec=catalog[key]
            truth,mesh=scoring_data(cache,folder,*key,current["frames"],spec,meshes)
            arm_poses={a:list(current["poses"]) for a in ARMS}
            arm_adds={a:[] for a in ARMS}
            if measured["frames"]:
                cap=captures[name]
                asset=work/cap["file"]
                if cap["sha256"]!=digest(asset) or current["archive_sha256"]!=cap["archive_sha256"] or cap["source_decision_sha256"]!=row["sha256"]:
                    raise ValueError("different public flow")
                packet=next((cache/folder/"inputs").glob("*"+cap["archive_sha256"]+".zip"))
                with ZipFile(packet) as z:
                    k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"],dtype=np.float64)
                    from replay_dex_observations import decode
                    height,width=decode(z,"depth/000000.png",-1).shape
                geometry=cache/"material-motion-audit/models"/MODELS[target-1]/"textured_simple.obj"
                vertices,faces=triangles(geometry)
                ranges={}
                def surface(i):
                    if i not in ranges:
                        if truth[i] is None:
                            ranges[i]=np.zeros((height,width),np.uint16)
                        else:
                            tf=truth[i]
                            rendered=render(vertices@tf[:3,:3].T+tf[:3,3],faces,k,height,width)
                            valid=np.isfinite(rendered)&(rendered>0)&(rendered<65)
                            ranges[i]=np.rint(np.where(valid,rendered,0)*1000).astype(np.uint16)
                    return ranges[i]
                track=[]
                with np.load(asset) as archive:
                    for f in measured["frames"]:
                        i=f["frame"]
                        groups={a:[] for a in ARMS}
                        diagnostics=[]
                        for e in f["edges"]:
                            if e["lag"]>16:
                                continue
                            j=e["source"]
                            data=archive[f"{j}_{i}"]
                            p,q=data[:,:2],data[:,2:4]
                            az,bz=data[:,4].astype(np.uint16),data[:,5].astype(np.uint16)
                            ra,rb=pixels(p,surface(j)),pixels(q,surface(i))
                            depths=((az,bz),(np.where(az>0,ra,0),np.where(bz>0,rb,0)),(ra,rb))
                            rec=dict(source=j,target=i,matched=len(p),admitted={})
                            if truth[i] is not None and truth[j] is not None:
                                motion=truth[i]@np.linalg.inv(truth[j])
                                rec["true_forward"]=reprojection(k,p,q,ra,motion)
                                rec["true_reverse"]=reprojection(k,q,p,rb,np.linalg.inv(motion))
                            for arm,(left,right) in zip(ARMS,depths,strict=True):
                                fit=metric_motion(k,p,q,left,right)
                                rec["admitted"][arm]=fit is not None
                                if arm=="raw" and ((fit is not None)!=("pose" in e)):
                                    raise ValueError("raw relative fit admission differs")
                                if fit is not None:
                                    m,c,fractions=fit
                                    parent=np.asarray(root["poses"][j])
                                    groups[arm].append(dict(lag=i-j,source=j,support=fractions,
                                                             pose=(m@parent).tolist(),center=np.linalg.solve(parent,np.r_[c,1])[:3].tolist()))
                            diagnostics.append(rec)
                        decisions={}
                        for arm in ARMS:
                            result=choose(groups[arm],range(1,17))
                            if arm=="raw" and (f["all16"]!=result):
                                raise ValueError("raw pose selection differs from frozen reference")
                            decisions[arm]=result
                            if result is not None:
                                arm_poses[arm][i]=result["pose"]
                                arm_adds[arm].append(i)
                        track.append(dict(frame=i,decisions=decisions,edges=diagnostics))
                details.append(dict(stream=name,annotation_sha256=spec["action_sha256"],render_mesh_sha256=digest(geometry),frames=track))
            report=dict(stream=name,subject=subject,session=session,native=row["native"])
            for arm in ARMS:
                metric=full_score(arm_poses[arm],truth,mesh)
                if arm=="raw" and metric!=row["all16"]:
                    raise ValueError("different native-depth score")
                errors=dex_frames([polar_so3(p) for p in arm_poses[arm]],truth,mesh,metric) if arm_adds[arm] else {}
                report[arm]=metric
                report[arm+"_added"]=[errors.get(i,{"frame":i}) for i in arm_adds[arm]]
            rows.append(report)
    if len(rows)!=48 or len(details)!=7:
        raise ValueError("incomplete panel")
    summary={arm:publication_comparison(((r["subject"],r["session"],r["native"],r[arm]) for r in rows),
                                        {(r["subject"],r["session"]) for r in rows}) for arm in ARMS}
    out.mkdir(exist_ok=True)
    (out/"oracle-scores.json").write_text(json.dumps(dict(rows=rows,summary=summary),indent=2,allow_nan=False)+"\n")
    (out/"oracle-edges.json.gz").write_bytes(gzip.compress(json.dumps(details,allow_nan=False).encode(),mtime=0))
    with tarfile.open(out/"public-matches.tar.gz","w:gz") as arc:
        for f in ["manifest.json",*(v["file"] for v in manifest)]:
            arc.add(work/f,arcname=f)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","work","out"):
        parser.add_argument(key,type=Path)
    score(**vars(parser.parse_args()))
