"""Check necessary range and image support before considering dense optical flow."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from first_output_fallback import PC, raw
from shared_material_reach import consistent
from replay_dex_observations import decode


def source_possible(mask, depth):
    y,x=np.nonzero(mask)
    if len(y)>16384:
        take=np.linspace(0,len(y)-1,16384,dtype=int)
        x,y=x[take],y[take]
    uv=np.column_stack((x,y))
    keep=consistent(depth,mask,uv)>0
    cells=uv[keep]//6
    fold=(cells[:,0]+cells[:,1])%2
    return all(np.count_nonzero(fold==i)>=8 and len(np.unique(cells[fold==i],axis=0))>=4 for i in (0,1))


def destination_possible(mask,depth):
    # Rounded destination points must be in this set before the reverse bearing fit.
    y,x=np.nonzero(mask & (depth>=80) & (depth<=4500))
    return bool(len(y) and np.any(consistent(depth,mask,np.column_stack((x,y)))>0))


def evaluate(cache):
    out=PC/"live-gap-bearings"
    meta=json.loads((out/"scores.json").read_bytes())
    counts=dict(gaps=0,previously_attempted=0,all_attempts_impossible=0,edges_before=0,edges_after=0,
                updates_with_possible_edge=0,first_flow_avoided_streams=0,skippable_delta_ms=0.,all_gap_delta_ms=0.)
    detail=[]
    with tarfile.open(out/"trajectories.tar.gz") as ar:
        for track in meta["tracks"]:
            name=track["stream"]
            off,on=[raw(ar,arm+"/"+name,track[arm]["sha256"]) for arm in ("off","on")]
            packet,=(cache/"verified-range-transfer/inputs").glob("*"+off["archive_sha256"]+".zip")
            last=None
            had_attempt=had_possible=False
            with ZipFile(packet) as z:
                @lru_cache(maxsize=5)
                def view(i):
                    mask=decode(z,f"seg/{i:06d}.png",-1)==off["target"]
                    depth=decode(z,f"depth/{i:06d}.png",-1)
                    _,_,w,h=cv2.boundingRect(mask.astype(np.uint8))
                    return min(w,h)>=4,source_possible(mask,depth),destination_possible(mask,depth)
                for i,primary in enumerate(off["poses"]):
                    if primary is not None:
                        last=i
                        continue
                    counts["gaps"]+=1
                    sources=[] if last is None else [j for j in dict.fromkeys((last,0)) if off["poses"][j] is not None and view(j)[0]]
                    if not view(i)[0] or not sources:
                        continue
                    had_attempt=True
                    # For recovered poses the worker stops after the first supporting reference.
                    if i in track["additions"]:
                        selected=next(v["gap"]["source_frame"] for v in on["pose_checks"] if v["frame"]==i and "gap" in v)
                        sources=sources[:sources.index(selected)+1]
                    possible=[j for j in sources if view(j)[1] and view(i)[2]]
                    if i in track["additions"] and selected not in possible:
                        raise ValueError(f"rejected real supplement {name} {i}")
                    delta=on["update_ms"][i]-off["update_ms"][i]
                    counts["previously_attempted"]+=1
                    counts["edges_before"]+=len(sources)
                    counts["edges_after"]+=len(possible)
                    counts["all_gap_delta_ms"]+=delta
                    if possible:
                        counts["updates_with_possible_edge"]+=1
                        had_possible=True
                    else:
                        counts["all_attempts_impossible"]+=1
                        counts["skippable_delta_ms"]+=delta
                    detail.append(dict(stream=name,frame=i,sources=sources,eligible=possible,elapsed_delta_ms=delta))
            counts["first_flow_avoided_streams"]+=int(had_attempt and not had_possible)
    return dict(counts=counts,frames=detail)


if __name__=="__main__":
    result=evaluate(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["counts"])
