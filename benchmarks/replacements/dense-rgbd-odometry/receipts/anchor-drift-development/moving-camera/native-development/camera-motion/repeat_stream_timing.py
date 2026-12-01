"""Alternate two registered workers on the same earlier opened scene and check every returned pose."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
sys.path.insert(0,str(HERE.parents[4]))
from audit_local_sdk_identity import expected_sources


def benchmark(cache, inputs, output, control, trial, original):
    reference = json.loads(gzip.decompress(original.read_bytes()))
    scene, name = reference["scene"], reference["object"]
    rows = []
    workers = {}
    for arm,repo in (("control",control),("trial",trial)):
        rev = subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()
        if subprocess.check_output(["git","-C",repo,"status","--porcelain","--","evidencescene"]):
            raise ValueError("uncommitted SDK source")
        workers[arm] = (repo,rev,expected_sources(repo,rev,repo/BENCH/"replay_dex_observations.py"))
    order = ("control","trial","trial","control","control","trial")
    for index,arm in enumerate(order):
        repo, revision, expected = workers[arm]
        run = output/f"{index+1}-{arm}"
        run.mkdir(parents=True,exist_ok=True)
        file = run/scene/(name+".json.gz")
        if not file.exists():
            env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(repo), str(cache/"contact-landmarks/overlay"))))
            with (run/"replay.log").open("w") as log:
                subprocess.run([sys.executable,str(repo/BENCH/"ycbm_validation.py"),
                                "--development-group",scene,"run",str(inputs),str(run),
                                "--scene",scene,"--target",name,"--backend","sdk-cuda","--measure-resources"],
                               check=True,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
        data = file.read_bytes()
        raw = json.loads(gzip.decompress(data))
        if any(raw[k]!=reference[k] for k in ("poses","pose_checks","decoded_inputs_sha256",
                    "initial_geometry_evidence","gpu","host_boot_sha256","frames","backend")):
            raise ValueError("output or input changed on a timed run")
        if raw["implementation"]["python_sources"] != expected:
            raise ValueError("unexpected timed worker")
        times = np.array(raw["update_ms"][1:])
        if len(times) != reference["frames"]-1 or not np.all(np.isfinite(times)&(times>0)):
            raise ValueError("incomplete update latencies")
        rows.append(dict(order=index+1,arm=arm,revision=revision,trajectory=str(file.relative_to(output)),
                         sha256=hashlib.sha256(data).hexdigest(),stream_elapsed_s=raw["stream_elapsed_s"],
                         p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                         peak_gpu_mib=raw["gpu_usage"]["sampled_gpu_peak_mib"],peak_rss_kib=raw["peak_rss_kib"]))
    return dict(scene=scene,target=name,device=reference["gpu"],rows=rows,
                medians={a:{k:float(np.median([r[k] for r in rows if r["arm"]==a]))
                            for k in ("stream_elapsed_s","p50_ms","p95_ms","peak_gpu_mib","peak_rss_kib")}
                         for a in workers})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache","inputs","output","control","trial","original"):
        p.add_argument(name,type=Path)
    print(json.dumps(benchmark(**vars(p.parse_args())),indent=2,allow_nan=False))
