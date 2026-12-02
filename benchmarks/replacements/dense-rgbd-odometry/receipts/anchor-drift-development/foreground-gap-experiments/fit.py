"""Fit camera-frame rigid motions to dense reciprocal RGB matches using public metric ranges."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from evidencescene.tracking._multiview_registration import rigid
from mixed_range import camera_points, project, pnp


def solve(matches, k):
    x = np.array(matches)
    if len(x) < 12:
        return None
    a,b = x[:,:3],x[:,3:6]
    p,q = camera_points(a,k),camera_points(b,k)
    cells = np.floor(a[:,:2]/5).astype(int)
    held = (cells[:,0]+2*cells[:,1]) % 3 == 0
    pair = (p[:,2]>0) & (q[:,2]>0)
    if np.count_nonzero(pair & ~held)<6 or np.count_nonzero(pair & held)<4:
        return None

    def residual(m):
        ab,z = project(p,m,k)
        ba,_ = project(q,np.linalg.inv(m),k)
        px = np.maximum(np.linalg.norm(ab-b[:,:2],axis=1), np.linalg.norm(ba-a[:,:2],axis=1))
        return np.maximum(px/2.0,abs(z-q[:,2])/.012)

    hypotheses = [np.eye(4)]
    for u,v,rev in [(p,b,False),(q,a,True)]:
        pose = pnp(u,v[:,:2],(~held)&(u[:,2]>0),k)
        if pose is not None:
            hypotheses.append(np.linalg.inv(pose) if rev else pose)
    fit = np.flatnonzero(pair & ~held)
    rng = np.random.default_rng(2026)
    # Fit in metric space as well, including when all depth-backed pixels lie on one face.
    for _ in range(32):
        idx = rng.choice(fit,3,replace=False)
        if np.linalg.norm(np.cross(p[idx[1]]-p[idx[0]],p[idx[2]]-p[idx[0]])) < 2e-5:
            continue
        hypotheses.append(rigid(p[idx],q[idx]))
    scores = [np.mean(np.minimum(residual(m)[fit],2.)) for m in hypotheses]
    best = hypotheses[np.argmin(scores)]
    close = fit[residual(best)[fit]<1.]
    if len(close)>=6:
        refined = rigid(p[close],q[close])
        if np.mean(np.minimum(residual(refined)[fit],2.)) < min(scores):
            best = refined
    hold = np.flatnonzero(held & pair)
    r = residual(best)
    good = hold[r[hold] < 1.]
    if len(good)<4 or len(good)<.70*len(hold) or np.median(r[hold])>.65:
        return None
    if len(np.unique(cells[good],axis=0))<3:
        return None
    for uv in (a[good,:2],b[good,:2]):
        spread = np.linalg.svd(uv-uv.mean(0),compute_uv=False)/np.sqrt(len(uv))
        if spread[1]<1.5:
            return None
    return best, np.median(q[good],axis=0), dict(held_cells=len(np.unique(cells[good],axis=0)),
        validation=float(np.mean(np.minimum(r[hold],2.))),fit_matches=len(close),raw_matches=len(x))


def infer(data,sdk,matches):
    output = []
    for clip in json.loads((data/"plan.json").read_bytes()):
        key = [clip[k] for k in ("subject","session","camera")]
        with ZipFile(data/"inputs"/clip["filename"]) as packet:
            k = np.array(json.loads(packet.read("camera.json"))["intrinsics"])
        with tarfile.open(sdk/"candidate-tracks.tar.gz") as tar:
            for target in clip["objects"]:
                name = "/".join(key)+f"/{target}.json.gz"
                raw = tar.extractfile(name).read()
                info = json.loads(gzip.decompress((matches/name).read_bytes()))
                if info["raw_sha256"] != hashlib.sha256(raw).hexdigest():
                    raise ValueError(name)
                poses = json.loads(gzip.decompress(raw))["poses"]
                gaps=[]
                for gap in info["gaps"]:
                    i=gap["frame"];proposals=[]
                    for anchor,records in gap["views"].items():
                        j=int(anchor)
                        if j>=i or poses[j] is None or poses[i] is not None:
                            raise ValueError("noncausal link or occupied output")
                        result=solve(records,k)
                        if result is not None:
                            m,center,evidence=result
                            proposals.append((m@poses[j],center,j,evidence))
                    proposals.sort(key=lambda h:h[3]["validation"])
                    agreed=None
                    for pose,center,j,_ in proposals:
                        for other,_,v,_ in proposals:
                            if j==v:continue
                            first=np.linalg.inv(pose)@np.r_[center,1.]
                            second=np.linalg.inv(other)@np.r_[center,1.]
                            if (np.linalg.norm(first-second)<.015 and
                                Rotation.from_matrix(pose[:3,:3].T@other[:3,:3]).magnitude()<np.deg2rad(12)):
                                agreed=pose;break
                        if agreed is not None:break
                    gaps.append(dict(frame=i,anchors=[dict(index=j,**e,pose=m.tolist()) for m,_,j,e in proposals],
                                     single=proposals[0][0].tolist() if proposals else None,
                                     agreed=agreed.tolist() if agreed is not None else None))
                output.append(dict(subject=key[0],session=key[1],camera=key[2],target=target,gaps=gaps))
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("data","sdk","matches","output"):p.add_argument(field,type=Path)
    a=p.parse_args();cv2.setRNGSeed(0);cv2.setNumThreads(1)
    a.output.write_text(json.dumps(infer(a.data,a.sdk,a.matches),separators=(",",":"))+"\n")
