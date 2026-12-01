"""Measure camera recovery stages while replaying a previously verified development stream."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import runpy
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np


def profile(replay, inputs, original):
    from evidencescene.tracking import _camera_surface_reentry as camera
    from evidencescene.tracking import _exterior_range_flow as exterior
    from evidencescene.tracking import _sparse_measured_surface as surface
    from evidencescene.tracking import _scene_motion_link as scene
    from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend

    ref = json.loads(gzip.decompress(original.read_bytes()))
    rows = []
    active = None
    stages = [
        (camera.CameraSurfaceReentry,"update","camera_recovery"), (camera.CameraObservation,"motion_from","camera_pair"),
        (scene.SceneMotionLink,"background","background_features"),
        (scene.SceneMotionLink,"estimate_from_features","background_pnp"), (camera,"exterior_motion","exterior_motion"),
        (exterior,"_dense_pair","exterior_flow"), (exterior,"_fit","exterior_pnp"),
        (surface.SparseSurface,"__init__","sparse_surface"), (camera,"compare_surface_motion","target_verification"),
    ]
    if hasattr(camera, "reciprocal_sparse_motion"):
        stages.append((camera, "reciprocal_sparse_motion", "reciprocal_exterior_fit"))
    def timed(fn,label):
        def wrapper(*args,**kwargs):
            if active is None:
                return fn(*args,**kwargs)
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            result = fn(*args,**kwargs)
            cp.cuda.get_current_stream().synchronize()
            active.setdefault(label,[]).append((perf_counter()-start)*1000)
            return result
        return wrapper
    base = MultiviewRgbdBackend.track_registered
    def track(self,frame):
        nonlocal active
        if active is not None:
            return base(self,frame)
        active = {}
        try:
            row = base(self,frame)
            rows.append(dict(frame=self._index-1,stages_ms=active))
            return row
        finally:
            active=None
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        for obj,key,label in stages:
            stack.enter_context(patch.object(obj,key,timed(getattr(obj,key),label)))
        stack.enter_context(patch.object(MultiviewRgbdBackend,"track_registered",track))
        scene_id,name = ref["scene"],ref["object"]
        sys.path.insert(0,str(replay.parent))
        sys.argv=[str(replay),"--development-group",scene_id,"run",str(inputs),tmp,"--scene",scene_id,
                  "--target",name,"--backend","sdk-cuda","--measure-resources"]
        runpy.run_path(str(replay),run_name="__main__")
        check=json.loads(gzip.decompress((Path(tmp)/scene_id/(name+".json.gz")).read_bytes()))
    if any(check[k]!=ref[k] for k in ("poses","pose_checks","implementation","decoded_inputs_sha256")):
        raise ValueError("profiled stream differs from original")
    summary={}
    for _,_,label in stages:
        samples=[v for r in rows for v in r["stages_ms"].get(label,[])]
        summary[label]=dict(calls=len(samples),total_s=sum(samples)/1000,
                            p50_ms=float(np.median(samples)) if samples else None)
    return dict(inclusive=True,scene=scene_id,target=name,summary=summary,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("replay","inputs","original","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_bytes(gzip.compress(json.dumps(profile(a.replay,a.inputs,a.original),allow_nan=False).encode(),mtime=0))
