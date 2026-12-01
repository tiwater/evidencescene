"""Replay both frozen SDK stages with audited source identity, paired process timing, and independent scoring."""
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

from stationary_challenge import HERE, ERRORS, jobs
from verify_stationary_sdk import HARNESS, bits
from audit_local_sdk_identity import expected_sources
from cache_dex_s0 import digest
from changed_dex_errors import dex_frames, polar_so3, scoring_data
from score_transfer import full_score


def gpu_snapshot():
    return subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,utilization.gpu",
                                    "--format=csv,noheader,nounits"],text=True).strip()


def stage(cache,work,repo,group,folder):
    if group=="fresh":
        return repo
    mode="normal" if folder=="dex-planar-grasp-transfer" else "diagnostic"
    path=work/repo.name/mode
    path.mkdir(parents=True,exist_ok=True)
    lib=path/"evidencescene"
    if not lib.exists():
        lib.symlink_to(repo/"evidencescene",target_is_directory=True)
    if lib.resolve()!=(repo/"evidencescene").resolve():
        raise ValueError("wrong SDK")
    if not (path/"benchmarks").exists():
        shutil.copytree(cache/"reciprocal-foreground-pose-guarded"/mode/"benchmarks",path/"benchmarks")
    return path


def replay(cache,work,tag,repo,revision,group,name,folder,raw,packet):
    staged=stage(cache,work,repo,group,folder)
    harness=staged/HARNESS
    if digest(harness)!=raw["implementation"]["python_sources"][HARNESS.name] or digest(packet)!=raw["archive_sha256"]:
        raise ValueError("different observations or instrumentation")
    output=work/"actual"/tag/group/name
    timing=output.with_suffix(".timing.json")
    if not output.exists() or not timing.exists():
        while True:
            available=next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
            gpu=gpu_snapshot()
            if int(available.split()[1])>=5767168 and int(gpu.split(",")[0])>=4096:
                break
            time.sleep(8)
        env=dict(os.environ,PYTHONPATH=str(staged)+os.pathsep+str(cache/"contact-landmarks/overlay"))
        start=time.perf_counter()
        subprocess.run([sys.executable,str(harness),str(packet),"sdk-cuda",str(raw["target"]),str(output)],
                       check=True,cwd=staged,env=env)
        wall=time.perf_counter()-start
        timing.write_text(json.dumps(dict(process_wall_s=wall,free_mib_and_util_before=gpu,
                                          free_mib_and_util_after=gpu_snapshot(),trajectory_sha256=digest(output)))+"\n")
    result=json.loads(gzip.decompress(output.read_bytes()))
    time_info=json.loads(timing.read_bytes())
    src={**raw["implementation"],"python_sources":expected_sources(repo,revision,harness)}
    if (time_info["trajectory_sha256"]!=digest(output) or result["implementation"]!=src or
        any(result[k]!=raw[k] for k in ("gpu","target","frames","host_boot_sha256","archive_sha256","decoded_inputs_sha256"))):
        raise ValueError(f"different worker or input {tag}/{group}/{name}")
    return result,time_info


def main(cache,work,out):
    repo_parent=Path("/home/hugh/tc")
    repos=dict(parent=repo_parent/"evidencescene-stationary-origin",trial=repo_parent/"evidencescene-reachable-sources")
    rev={}
    for arm,locked in (("parent","b4977dd"),("trial","74e877a")):
        values=[subprocess.check_output(["git","-C",str(repos[arm]),"rev-parse",ref],text=True).strip() for ref in ("HEAD",locked)]
        if values[0]!=values[1]:
            raise ValueError("unregistered SDK revision")
        rev[arm]=values[0]
    prev=HERE/"stationary-challenge"
    verified={(r["group"],r["stream"]):r for r in json.loads((prev/"sdk-verification.json").read_bytes())["rows"]}
    expanded=ERRORS/"expanded-source-grasped"
    extra={r["stream"]:r for r in json.loads((expanded/"scores.json").read_bytes())["rows"]}
    rows=[]
    paired_index=0
    meshes={}
    with tarfile.open(prev/"sdk-trajectories.tar.gz") as archive,tarfile.open(expanded/"decisions.tar.gz") as oracle:
        for group,name,spec,folder,blob,sha,_,packet,_ in jobs(cache):
            if hashlib.sha256(blob).hexdigest()!=sha:
                raise ValueError("different original SDK")
            ordinary=json.loads(gzip.decompress(blob))
            member=str(Path(group)/name)
            old=archive.extractfile(member).read()
            v=verified[group,str(name)]
            if hashlib.sha256(old).hexdigest()!=v["sha256"]:
                raise ValueError("parent changed")
            parent=json.loads(gzip.decompress(old))
            predicted=list(parent["poses"])
            if group=="opened":
                control=oracle.extractfile(str(name)).read()
                if hashlib.sha256(control).hexdigest()!=extra[str(name)]["sha256"]:
                    raise ValueError("different frozen decision")
                for f in json.loads(gzip.decompress(control))["frames"]:
                    if f["all16"] is not None:
                        if predicted[f["frame"]] is not None:
                            raise ValueError("expected missing pose")
                        predicted[f["frame"]]=f["all16"]["pose"]
            paired=(group=="opened" and any(p is None for p in ordinary["poses"])) or (group=="fresh" and v["changed"]>0)
            order=["trial"]
            if paired:
                order=["parent","trial"] if paired_index%2==0 else ["trial","parent"]
                paired_index+=1
            clock={}
            for tag in order:
                raw,t=replay(cache,work,tag,repos[tag],rev[tag],group,name,folder,ordinary,packet)
                if tag=="parent" and any(bits(a)!=bits(b) for a,b in zip(parent["poses"],raw["poses"],strict=True)):
                    raise ValueError("repeated baseline differs")
                if tag=="trial":
                    trial=raw
                if paired:
                    clock[tag]=dict(**t,update_ms_p50_p95=np.percentile(raw["update_ms"],[50,95]).tolist(),
                                    stream_elapsed_s=raw["stream_elapsed_s"],cold_start_s=raw["cold_start_to_first_output_s"],
                                    rss_mib=raw["peak_rss_kib"]/1024,gpu_mib=raw["gpu_usage"]["sampled_gpu_peak_mib"])
            differences=[i for i,(a,b) in enumerate(zip(trial["poses"],predicted,strict=True)) if bits(a)!=bits(b)]
            changed=[i for i,(a,b) in enumerate(zip(trial["poses"],parent["poses"],strict=True)) if bits(a)!=bits(b)]
            subject,session,camera,file=name.parts
            truth,mesh=scoring_data(cache,folder,subject,session,camera,int(file.split(".")[0]),trial["frames"],spec,meshes)
            scores=[full_score(raw["poses"],truth,mesh) for raw in (parent,trial)]
            errors=dex_frames([polar_so3(p) for p in trial["poses"]],truth,mesh,scores[1]) if changed else {}
            rows.append(dict(group=group,stream=str(name),frames=trial["frames"],parent=scores[0],trial=scores[1],
                             unexpected=differences,changed=[dict(frame=i,trial=errors.get(i)) for i in changed],
                             order=order,resources=clock,sha256=digest(work/"actual/trial"/member)))
            print(f"verified {len(rows)}/78 {member} unexpected={differences}",flush=True)
    if len(rows)!=78 or paired_index!=11:
        raise ValueError("incomplete accuracy or paired resource roster")
    out.mkdir(exist_ok=True)
    with tarfile.open(out/"trajectories.tar.gz","w:gz") as archive:
        for r in rows:
            for tag in r["order"]:
                name=Path(tag)/r["group"]/r["stream"]
                archive.add(work/"actual"/name,arcname=str(name))
    (out/"verified.json").write_text(json.dumps(dict(revisions=rev,rows=rows),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","work","out"):
        p.add_argument(key,type=Path)
    main(**vars(p.parse_args()))
