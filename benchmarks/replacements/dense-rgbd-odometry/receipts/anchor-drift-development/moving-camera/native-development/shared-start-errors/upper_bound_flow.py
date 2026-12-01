"""Prove a subset of optical-flow fits impossible from native range, spatial cells and color."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from cache_dex_s0 import digest
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs


def color_bins(rgb):
    q=rgb.astype(np.int32)//16
    return (q[:,0]*16+q[:,1])*16+q[:,2]


def lookup(bins):
    available=np.zeros(4096,dtype=np.uint8)
    available[bins]=1
    return maximum_filter(available.reshape(16,16,16),size=7,mode="constant",cval=0).ravel()


def source_grid(rgb,mask,z):
    y,x=np.nonzero(mask)
    if len(x)>16384:
        keep=np.linspace(0,len(x)-1,16384,dtype=int)
        x,y=x[keep],y[keep]
    return (color_bins(rgb[y,x]),y//3*((mask.shape[1]+2)//3)+x//3,
            (x//7+2*(y//7))%4==0,z[y,x]>0)


def upper_bound(source,any_target,measured_target):
    colors,cells,fold,native=source
    any_matches=any_target[colors]>0
    target_matches=measured_target[colors]>0
    possible=[]
    depth_only=[]
    for side in (fold,~fold):
        depth_only.append(len(np.unique(cells[side&native])))
        possible.extend(len(np.unique(cells[side&eligible])) for eligible in (native&any_matches,target_matches))
    return depth_only,possible


def evaluate(cache):
    folder=HERE/"expanded-source-grasped"
    rows=json.loads((folder/"scores.json").read_bytes())["rows"]
    catalogs=catalog_inputs()
    all_rows=[]
    overhead=0.
    with tarfile.open(folder/"decisions.tar.gz") as arcs:
        for row in rows:
            path=row["stream"]
            blob=arcs.extractfile(path).read()
            if hashlib.sha256(blob).hexdigest()!=row["sha256"]:
                raise ValueError("different edge set")
            raw=json.loads(gzip.decompress(blob))
            if not raw["frames"]:
                continue
            subject,session,camera,file=path.split("/")
            target=int(file.split(".")[0])
            fold,_=catalogs[subject,session,camera,target]
            packet,=(cache/fold/"inputs").glob(f"{session}-{camera}-*.zip")
            if not packet.stem.endswith(digest(packet)):
                raise ValueError("wrong observations")
            targets={f["frame"]:[e for e in f["edges"] if e["lag"]<=16] for f in raw["frames"]}
            needed={e["source"] for edges in targets.values() for e in edges}
            sources={}
            with ZipFile(packet) as z:
                for i in range(json.loads(z.read("camera.json"))["frames"]):
                    if i not in needed and not targets.get(i):
                        continue
                    mask=decode(z,f"seg/{i:06d}.png",-1)==target
                    rgb=cv2.cvtColor(decode(z,f"rgb/{i:06d}.jpg",1),cv2.COLOR_BGR2RGB)
                    depth=decode(z,f"depth/{i:06d}.png",-1)
                    t=perf_counter()
                    if i in needed:
                        sources[i]=source_grid(rgb,mask,depth)
                    if targets.get(i):
                        all_colors=color_bins(rgb[mask])
                        any_target=lookup(all_colors)
                        measured_target=lookup(all_colors[depth[mask]>0])
                        for e in targets[i]:
                            depth_only,counts=upper_bound(sources[e["source"]],any_target,measured_target)
                            reject=min(counts)<6
                            if reject and "pose" in e:
                                raise ValueError("suppressed admitted fit")
                            all_rows.append(dict(stream=path,frame=i,source=e["source"],lag=e["lag"],
                                                 native_cells=depth_only,max_cells=counts,excluded=reject,
                                                 admitted="pose" in e,flow_fit_ms=e["elapsed_ms"]))
                    overhead+=perf_counter()-t
    if len(all_rows)!=659:
        raise ValueError("incomplete flow roster")
    return dict(rows=all_rows,elapsed_preflight_ms=1000*overhead)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    print(json.dumps(evaluate(p.parse_args().cache),allow_nan=False))
