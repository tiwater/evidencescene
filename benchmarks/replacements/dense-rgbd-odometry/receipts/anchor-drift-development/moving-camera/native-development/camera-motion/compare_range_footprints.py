"""Compare measured CPU and CUDA surfaces and their synchronized construction times."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import cupy as cp
import cv2
import numpy as np

from local_links import load_frame, observation_source


def compare(cache, repo, scene, target, control, trial):
    rel = "evidencescene/tracking/_sparse_measured_surface.py"
    with tempfile.TemporaryDirectory() as tmp:
        classes = {}
        for key, rev in (("control", control), ("trial", trial)):
            data = subprocess.check_output(["git", "-C", str(repo), "show", f"{rev}:{rel}"])
            p = Path(tmp)/(key+".py")
            p.write_bytes(data)
            spec = importlib.util.spec_from_file_location("evidencescene.tracking."+key, p)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            classes[key] = module.SparseSurface
        _, folder, k, label = observation_source(cache,scene,target)
        frames = len(list(folder.glob("*.seg.png")))
        rows = []
        warm = False
        for index in range(0,frames,4):
            frame = load_frame(folder,index,label,k)
            pair = {name:cls(frame) for name,cls in classes.items()}
            first, second = pair["control"], pair["trial"]
            if first.ready != second.ready:
                raise ValueError(f"different surface readiness at {index}")
            if first.ready:
                for a,b in zip(first.samples, second.samples, strict=True):
                    np.testing.assert_array_equal(a.get(), b.get())
                for field in ("depth","mask","low"):
                    np.testing.assert_array_equal(getattr(first,field).get(),getattr(second,field).get())
                valid = first.low.get() > 0
                np.testing.assert_array_equal(first.color.get()[valid],second.color.get()[valid])
                np.testing.assert_array_equal(first.intrinsics,second.intrinsics)
                warm = True
            # The parity construction above warms compiled kernels prior to timing.
            times = {key:[] for key in classes}
            for repeat in range(4):
                order = ("control","trial") if (index//4+repeat)%2==0 else ("trial","control")
                for key in order:
                    cp.cuda.get_current_stream().synchronize()
                    start = perf_counter()
                    surface = classes[key](frame)
                    cp.cuda.get_current_stream().synchronize()
                    times[key].append((perf_counter()-start)*1000)
                    del surface
            rows.append(dict(frame=index, source_hash=frame.evidence_hash,ready=first.ready,times_ms=times))
        if not warm:
            raise ValueError("no usable surfaces")
    summary = {}
    for kind, data in (("all",rows),("ready",[r for r in rows if r["ready"]])):
        summary[kind] = {name:dict(zip(("p50_ms","p95_ms"),
                           np.percentile([np.median(r["times_ms"][name]) for r in data],[50,95]).tolist()))
                         for name in classes}
    return dict(scene=scene, target=target, control=control, trial=trial, frames=frames,
                device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), rows=rows, summary=summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache","repo"):
        p.add_argument(name,type=Path)
    for name in ("scene","target","control","trial"):
        p.add_argument(name)
    cv2.setNumThreads(1)
    print(json.dumps(compare(**vars(p.parse_args())),indent=2,allow_nan=False))
