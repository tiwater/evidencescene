"""Test two independent short metric paths without using a synthesized pose as an absolute source."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from replay_dex_observations import decode
from reciprocal_pixel_pose import agreement


def extend(packet, ordinary, direct, sdk):
    original = json.loads(gzip.decompress(ordinary.read_bytes()))
    calculated = json.loads(gzip.decompress(direct.read_bytes()))
    issued = json.loads(gzip.decompress(sdk.read_bytes()))
    if (calculated["prior_sha256"]!=hashlib.sha256(ordinary.read_bytes()).hexdigest()
        or issued["poses"]!=calculated["poses"] or hashlib.sha256(packet.read_bytes()).hexdigest()!=issued["archive_sha256"]):
        raise ValueError("public motion, inputs or previous output differs")
    incoming = defaultdict(list)
    for e in calculated["edges"]:
        incoming[e["target"]].append((e["source"],np.asarray(e["motion"]),e["support"]))
    output = list(issued["poses"])
    additions = []
    with ZipFile(packet) as z:
        k=np.array(json.loads(z.read("camera.json"))["intrinsics"])
        for i,current in enumerate(output):
            if current is not None:
                continue
            paths=[]
            for j,m,quality in incoming[i]:
                if original["poses"][j] is not None:
                    paths.append((quality,[j],m@np.asarray(original["poses"][j])))
                    continue
                for root,previous,prior_quality in incoming[j]:
                    if original["poses"][root] is not None:
                        paths.append((min(quality,prior_quality),[root,j],
                                      m@previous@np.asarray(original["poses"][root])))
            if len(paths)<2:
                continue
            depth=decode(z,f"depth/{i:06d}.png",-1)
            target=decode(z,f"seg/{i:06d}.png",-1)==issued["target"]
            y,x=np.nonzero(target & (depth>0))
            if not len(x):
                continue
            rays=np.column_stack((x,y,np.ones(len(x)))) @ np.linalg.inv(k).T
            center=np.median(rays*(.001*depth[y,x,None]),axis=0)
            paths.sort(key=lambda p:(-p[0],len(p[1]),-p[1][0]))
            for idx,(q,first,a) in enumerate(paths):
                accepted=False
                for q2,second,b in paths[idx+1:]:
                    if abs(first[0]-second[0])<4 or set(first).intersection(second) or max(len(first),len(second))<2:
                        continue
                    point_in_object=np.linalg.solve(b,np.r_[center,1.])[:3]
                    deg,dist=agreement(a,b,point_in_object)
                    if deg<=5 and dist<=.010:
                        additions.append(dict(frame=i,first=first,second=second,quality=[q,q2],angle_deg=deg,center_m=dist))
                        output[i]=a.tolist()
                        accepted=True
                        break
                if accepted:
                    break
    return dict(prior_sha256=calculated["prior_sha256"],archive_sha256=issued["archive_sha256"],
                direct_artifact_sha256=hashlib.sha256(direct.read_bytes()).hexdigest(),
                poses=output,edges=calculated["edges"],new_two_edge=additions,
                additions=sorted(calculated["additions"]+additions,key=lambda e:e["frame"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("packet","ordinary","direct","sdk","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    r=extend(a.packet,a.ordinary,a.direct,a.sdk)
    a.output.write_bytes(gzip.compress(json.dumps(r,allow_nan=False).encode(),mtime=0))
