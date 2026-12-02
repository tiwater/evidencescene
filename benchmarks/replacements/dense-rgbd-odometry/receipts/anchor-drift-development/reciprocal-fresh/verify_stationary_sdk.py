"""Run the final-pose challenger through the SDK and check every position against the frozen replay."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np

from stationary_challenge import HERE, jobs
from audit_local_sdk_identity import expected_sources
from cache_dex_s0 import digest

HARNESS=Path("benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py")


def bits(matrix):
    return None if matrix is None else np.asarray(matrix,dtype="<f8").tobytes()


def run(cache,work,repo,out):
    revision=subprocess.check_output(["git","-C",str(repo),"rev-parse","b4977dd"],text=True).strip()
    if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()!=revision:
        raise ValueError("different SDK checkout")
    registered=json.loads((HERE/"stationary-challenge/scores.json").read_bytes())
    expected={(r["group"],r["stream"]):r for r in registered["rows"]}
    rows=[]
    with tarfile.open(HERE/"stationary-challenge/trajectories.tar.gz") as prototype:
        for group,name,spec,folder,blob,sha,_,packet,_ in jobs(cache):
            if hashlib.sha256(blob).hexdigest()!=sha:
                raise ValueError("different parent")
            parent=json.loads(gzip.decompress(blob))
            worker=repo
            if group=="opened":
                mode="normal" if folder=="dex-planar-grasp-transfer" else "diagnostic"
                worker=work/mode
                worker.mkdir(parents=True,exist_ok=True)
                sdk=worker/"evidencescene"
                if not sdk.exists():
                    sdk.symlink_to(repo/"evidencescene",target_is_directory=True)
                if sdk.resolve()!=(repo/"evidencescene").resolve():
                    raise ValueError("different staged SDK")
                if not (worker/"benchmarks").exists():
                    shutil.copytree(cache/"reciprocal-foreground-pose-guarded"/mode/"benchmarks",worker/"benchmarks")
            harness=worker/HARNESS
            if digest(harness)!=parent["implementation"]["python_sources"][HARNESS.name] or digest(packet)!=parent["archive_sha256"]:
                raise ValueError("different inputs or harness")
            path=work/"actual"/group/name
            if not path.exists():
                while True:
                    available=next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
                    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
                    if int(available.split()[1])>=5767168 and int(gpu.splitlines()[0])>=4096:
                        break
                    time.sleep(8)
                env=dict(os.environ,PYTHONPATH=str(worker)+os.pathsep+str(cache/"contact-landmarks/overlay"))
                subprocess.run([sys.executable,str(harness),str(packet),"sdk-cuda",str(parent["target"]),str(path)],
                               cwd=worker,env=env,check=True)
            raw=json.loads(gzip.decompress(path.read_bytes()))
            identity={**parent["implementation"],"python_sources":expected_sources(repo,revision,harness)}
            if raw["implementation"]!=identity or any(raw[k]!=parent[k] for k in ("target","frames","gpu","host_boot_sha256","decoded_inputs_sha256","archive_sha256")):
                raise ValueError(f"unmatched worker or input {name}")
            oracle=prototype.extractfile(str(Path(group)/name)).read()
            if hashlib.sha256(oracle).hexdigest()!=expected[group,str(name)]["trajectory_sha256"]:
                raise ValueError("different registered procedure")
            trial=json.loads(gzip.decompress(oracle))
            mismatches=[i for i,(a,b) in enumerate(zip(raw["poses"],trial["poses"],strict=True)) if bits(a)!=bits(b)]
            evidence={e["frame"]:e["temporal"] for e in raw.get("pose_checks",[]) if (e.get("temporal") or {}).get("method")=="stationary_pose_verified_against_initial_and_later_surface"}
            witness_errors=[]
            for change in trial["changes"]:
                i=change["frame"]
                observed=evidence.get(i)
                if observed is None or any(observed[k]!=change[k] for k in ("initial_check","secondary_check")) or observed["secondary_link"]!=change["initial_link"]:
                    witness_errors.append(i)
            rows.append(dict(group=group,stream=str(name),frames=raw["frames"],mismatches=mismatches,witness_errors=witness_errors,
                             changed=len(trial["changes"]),sha256=digest(path)))
            print(f"collected {len(rows)}/78 {group} {name} pose differences {mismatches}",flush=True)
    if len(rows)!=78:
        raise ValueError("incomplete roster")
    out.mkdir(exist_ok=True)
    with tarfile.open(out/"sdk-trajectories.tar.gz","w:gz") as archive:
        for r in rows:
            name=Path(r["group"])/r["stream"]
            archive.add(work/"actual"/name,arcname=str(name))
    (out/"sdk-verification.json").write_text(json.dumps(dict(candidate=revision,rows=rows),indent=2)+"\n")
    if any(r["mismatches"] or r["witness_errors"] for r in rows):
        raise ValueError("SDK/prototype disagreement; see archived diagnostics")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","work","repo","out"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
