"""Rescore sensor-only object proposals and the original native/SDK outputs on the complete track."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

from local_links import observation_source

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from score_ycbm_common_start import compare_track, read_meshes, read_references


def score(cache, meshes, packet):
    trial=json.loads(gzip.decompress(packet.read_bytes()))
    scene,name=trial["scene"],trial["object"]
    root=HERE.parents[2]
    prior=json.loads((HERE.parent/"scores.json").read_bytes())
    record=next(x for x in prior["tracks"] if (x["scene"],x["object"])==(scene,name))
    decoded=trial["decoded_inputs_sha256"]
    if record["candidate_sha256"]!=trial["parent_pose_sha256"] or record["decoded_inputs_sha256"]!=decoded:
        raise ValueError("different SDK stream")
    native=root/"matched-t4/integrated-all-open"/scene/"control-tracks.tar.gz"
    sdk=root/"moving-camera/first-metric-link/bearing-only-parent"/scene/"trajectories.tar.gz"
    tracks={}
    for arm,source,member in (("control",native,name+".json.gz"),("candidate",sdk,f"candidate/{scene}/{name}.json.gz")):
        with tarfile.open(source) as t:
            raw=t.extractfile(member).read()
        if hashlib.sha256(raw).hexdigest()!=record[arm+"_sha256"]:
            raise ValueError("different original trajectory")
        tracks[arm]=json.loads(gzip.decompress(raw))["poses"]
    original,_,_,_=observation_source(cache,scene,name)
    truth=read_references(original/"truth"/scene,len(trial["poses"]))[name]
    mesh,identity=read_meshes(meshes,{name})[name]
    if identity!=record["model_sha256"]:
        raise ValueError("different object mesh")
    first=record["first_visible"]
    before=compare_track(tracks,truth,first,mesh)
    for key in ("primary","common"):
        if before.get(key)!=record.get(key):
            raise ValueError("unable to reproduce prior score")
    added=[]
    evidence={r["frame"]:r for r in trial["rows"]}
    gauge=np.linalg.inv(tracks["candidate"][first])@truth[first]
    for i,(old,new) in enumerate(zip(tracks["candidate"],trial["poses"],strict=True)):
        if old is not None and old!=new:
            raise ValueError("previous output was changed")
        if old is None and new is not None:
            if not ("route" in evidence[i] or "selected" in evidence[i]):
                raise ValueError("missing verification")
            if truth[i] is None:
                added.append(dict(frame=i,status="no_reference"))
                continue
            pose=np.asarray(new)@gauge
            delta=pose[:3]-truth[i][:3]
            add=float(1000*np.linalg.norm(mesh@delta[:,:3].T+delta[:,3],axis=1).mean())
            angle=float(np.rad2deg(Rotation.from_matrix(pose[:3,:3]@truth[i][:3,:3].T).magnitude()))
            added.append(dict(frame=i,add_mm=add,angle_deg=angle))
    after=compare_track(dict(control=tracks["control"],candidate=trial["poses"]),truth,first,mesh)
    return dict(scene=scene,object=name,added=added,parent=before,trial=after,
                packet_sha256=hashlib.sha256(packet.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cache","meshes","packet"):
        p.add_argument(k,type=Path)
    print(json.dumps(score(**vars(p.parse_args())),indent=2,allow_nan=False))
