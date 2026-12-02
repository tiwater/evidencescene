"""Propose missing object poses from two independently checked metric PnP links on public flow."""
import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from evidencescene.tracking._temporal_bearing_pose import pose_fit, project
from replay_dex_observations import decode


def agreement(a, b, center):
    angle = np.degrees(np.arccos(np.clip((np.trace(a[:3,:3].T @ b[:3,:3])-1)/2, -1, 1)))
    diff = ((a-b) @ np.r_[center,1.])[:3]
    return float(angle), float(np.linalg.norm(diff))


def lift(camera, pixels, depth):
    x, y = np.rint(pixels).astype(int).T
    z = depth[y, x] * .001
    rays = np.column_stack((pixels, np.ones(len(z)))) @ np.linalg.inv(camera).T
    return rays*z[:, None], z > 0


def checked_fit(xyz, measured, uv, k, fold):
    train, test = measured & fold, measured & ~fold
    if min(train.sum(), test.sum()) < 6:
        return None
    m = pose_fit(xyz[train], uv[train], k)
    if m is None:
        return None
    pred, depth = project(xyz[test], m, k)
    ok = (np.linalg.norm(pred-uv[test],axis=1)<2.5) & (depth>0)
    support = float(ok.mean())
    if support < .8:
        return None
    return m, support


def solve_edge(k, pairs, source_depth, target_depth):
    data = np.asarray(pairs, dtype=float).reshape(-1,4)
    if len(data) < 12:
        return None
    p,q = data[:,:2],data[:,2:]
    source, a = lift(k,p,source_depth)
    dest, b = lift(k,q,target_depth)
    x,y = np.rint(p).astype(int).T
    fold = (x//7 + 2*(y//7))%4==0
    if min(a.sum(),b.sum()) < 12:
        return None
    center = np.median(source[a],axis=0)
    estimates = []
    fractions = []
    for group in (fold, ~fold):
        left = checked_fit(source,a,q,k,group)
        right = checked_fit(dest,b,p,k,~group)
        if left is None or right is None:
            return None
        estimates.extend((left[0],np.linalg.inv(right[0])))
        fractions.extend((left[1],right[1]))
    for i, m in enumerate(estimates):
        for other in estimates[:i]:
            deg, dist = agreement(m,other,center)
            if deg>5 or dist>.01:
                return None
    return estimates[0], min(fractions), center


def run(matches, trajectory, packet):
    blob = matches.read_bytes()
    fields = json.loads(gzip.decompress(blob))
    original = trajectory.read_bytes()
    raw = json.loads(gzip.decompress(original))
    if (fields["archive_sha256"] != raw["archive_sha256"] or fields["target"] != raw["target"]
            or hashlib.sha256(packet.read_bytes()).hexdigest() != fields["archive_sha256"]):
        raise ValueError("public inputs differ")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    records = {}
    for edge in fields["edges"]:
        records[edge["source"],edge["target"]] = edge["pixels"]
    history = deque(maxlen=16)
    output = list(raw["poses"])
    edges, additions = [], []
    with ZipFile(packet) as inputs:
        k = np.asarray(json.loads(inputs.read("camera.json"))["intrinsics"])
        for i,p in enumerate(raw["poses"]):
            depth = decode(inputs,f"depth/{i:06d}.png",-1)
            candidates = []
            for j,z,root in history:
                if (j,i) not in records:
                    continue
                edge = solve_edge(k,records[j,i],z,depth)
                if edge is None:
                    continue
                m,support,center = edge
                edges.append(dict(source=j,target=i,motion=m.tolist(),support=support))
                if root is not None and p is None:
                    candidate = m @ root
                    # Express the measured source point in the common object coordinate frame.
                    world = np.linalg.solve(root,np.r_[center,1.])[:3]
                    candidates.append((support,j,candidate,world))
            candidates.sort(key=lambda a:(-a[0],-a[1]))
            for idx,(support,j,candidate,world) in enumerate(candidates):
                corroborated = False
                for _,other,alternate,other_world in candidates[idx+1:]:
                    if abs(j-other)<4:
                        continue
                    deg, dist = agreement(candidate,alternate,(world+other_world)/2)
                    if deg<=5 and dist<=.01:
                        additions.append(dict(frame=i,source=j,second=other,angle_deg=deg,center_m=dist))
                        output[i] = candidate.tolist()
                        corroborated = True
                        break
                if corroborated:
                    break
            history.append((i,depth,None if p is None else np.asarray(p)))
    return dict(public_flow_sha256=hashlib.sha256(blob).hexdigest(),prior_sha256=hashlib.sha256(original).hexdigest(),
                archive_sha256=fields["archive_sha256"],poses=output,edges=edges,additions=additions)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("matches","trajectory","packet","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    result=run(args.matches,args.trajectory,args.packet)
    args.output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
