"""Count where exterior SIFT pairs lose metric support on an opened RGB-D sequence."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import cv2
import cupy as cp
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"first-metric-link"))
from check_alignment import observation_source
from measure_links import load_frame
from evidencescene.tracking._scene_motion_link import SceneMotionLink
from evidencescene.tracking._sift_background_matches import cuda_sift_pairs


def run(cache, trace, scene, target, correspondences):
    _, folder, k, ix = observation_source(cache, scene, target)
    rows = json.loads(gzip.decompress(trace.read_bytes()))
    references = {}
    result = []
    for frame in sorted({r["frame"] for r in rows}):
        current = load_frame(folder, frame, ix, k)
        view = SceneMotionLink(current,cuda=True)
        for row in [r for r in rows if r["frame"] == frame and r["measured_seeds"] >= 18]:
            index = row["source"]
            if index not in references:
                earlier = load_frame(folder,index,ix,k)
                ref = SceneMotionLink(earlier,cuda=True)
                references[index] = (ref, cp.asarray(ref.descriptors) if ref.descriptors is not None else None)
            ref, desc = references[index]
            info = dict(frame=frame, source=index, current_points=len(view.points), source_points=len(ref.points))
            if desc is not None and view.descriptors is not None and min(len(desc),len(view.descriptors)) >= 24:
                dst, src = cuda_sift_pairs(view.descriptors,desc)
                x,y = np.rint(view.points[dst]).astype(int).T
                u,v = np.rint(ref.points[src]).astype(int).T
                measured = current.depth_mm[y,x] > 0
                prior_measured = ref.first_depth[v,u] > 0
                cells = np.floor(ref.points[src][measured]/32).astype(int)
                held = (cells[:,0] + 2*cells[:,1]) % 4 == 0
                info.update(matches=len(dst), current_measured=int(measured.sum()), prior_measured=int(prior_measured.sum()),
                            train=int((~held).sum()), validation_cells=len(np.unique(cells[held],axis=0)))
                if correspondences:
                    info["current_uv"] = view.points[dst].tolist()
                    info["source_uv"] = ref.points[src].tolist()
                    info["current_z_mm"] = current.depth_mm[y,x].tolist()
                    info["source_z_mm"] = ref.first_depth[v,u].tolist()
            result.append(info)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cache","trace"):
        p.add_argument(k,type=Path)
    p.add_argument("scene")
    p.add_argument("target")
    p.add_argument("--correspondences", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())),allow_nan=False))
