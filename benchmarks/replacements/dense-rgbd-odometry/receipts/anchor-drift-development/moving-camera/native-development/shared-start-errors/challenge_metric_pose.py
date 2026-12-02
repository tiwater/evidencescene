"""Challenge ordinary outputs only when bidirectional tracked native rays reject them in both folds."""
import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from reciprocal_pixel_pose import agreement, lift, solve_edge
from replay_dex_observations import decode


def support(motion, pixels, matches, depth, k, held):
    points, measured = lift(k,pixels,depth)
    projected = points @ motion[:3,:3].T + motion[:3,3]
    image = projected @ k.T
    uv = image[:,:2] / np.maximum(image[:,2:], .001)
    good = (np.linalg.norm(uv-matches,axis=1) < 2.5) & (projected[:,2]>0)
    result=[]
    for side in (held,~held):
        take = measured & side
        if take.sum()<6:
            return None
        result.append(float(good[take].mean()))
    return result


def run(packet, trajectory, matches):
    raw = json.loads(gzip.decompress(trajectory.read_bytes()))
    pixels = json.loads(gzip.decompress(matches.read_bytes()))
    if (hashlib.sha256(packet.read_bytes()).hexdigest()!=pixels["archive_sha256"]
        or (pixels["archive_sha256"],pixels["target"])!=(raw["archive_sha256"],raw["target"])):
        raise ValueError("input identities differ")
    pairs = {(e["source"],e["target"]):e["pixels"] for e in pixels["edges"]}
    poses=list(raw["poses"])
    recent=deque(maxlen=16)
    changes=[]
    diagnostics=[]
    with ZipFile(packet) as z:
        k=np.asarray(json.loads(z.read("camera.json"))["intrinsics"])
        for i,ordinary in enumerate(raw["poses"]):
            depth=decode(z,f"depth/{i:06d}.png",-1)
            proposals=[]
            if ordinary is not None:
                for j,source,old_depth in recent:
                    if (j,i) not in pairs or source is None:
                        continue
                    data=pairs[j,i]
                    solution=solve_edge(k,data,old_depth,depth)
                    if solution is None:
                        continue
                    motion,quality,center=solution
                    before=np.asarray(ordinary)@np.linalg.inv(source)
                    coords=np.asarray(data)
                    a,b=coords[:,:2],coords[:,2:]
                    x,y=np.rint(a).astype(int).T
                    held=(x//7+2*(y//7))%4==0
                    tests=[]
                    for m in (before,motion):
                        forward=support(m,a,b,old_depth,k,held)
                        backward=support(np.linalg.inv(m),b,a,depth,k,held)
                        tests.append(None if forward is None or backward is None else forward+backward)
                    accepted=(None not in tests and max(tests[0])<=.2 and min(tests[1])>=.8)
                    diagnostics.append(dict(frame=i,source=j,ordinary=tests[0],challenger=tests[1],contradicted=accepted))
                    if accepted:
                        world=np.linalg.solve(source,np.r_[center,1.])[:3]
                        proposals.append((quality,j,motion@source,world))
            proposals.sort(key=lambda a:(-a[0],-a[1]))
            for ix,(_,j,first,center) in enumerate(proposals):
                chosen=False
                for _,other,second,other_center in proposals[ix+1:]:
                    if abs(j-other)<4:
                        continue
                    angle,dist=agreement(first,second,(center+other_center)/2)
                    if angle<=5 and dist<=.010:
                        poses[i]=first.tolist()
                        changes.append(dict(frame=i,sources=[j,other],angle_deg=angle,center_m=dist))
                        chosen=True
                        break
                if chosen:
                    break
            # Disputed primary outputs cannot become fresh roots after a correction.
            root=None if ordinary is None or (changes and changes[-1]["frame"]==i) else np.asarray(ordinary)
            recent.append((i,root,depth))
    return dict(poses=poses,changes=changes,diagnostics=diagnostics,
                trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),matches_sha256=hashlib.sha256(matches.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","trajectory","matches","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    result=run(args.packet,args.trajectory,args.matches)
    args.output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
