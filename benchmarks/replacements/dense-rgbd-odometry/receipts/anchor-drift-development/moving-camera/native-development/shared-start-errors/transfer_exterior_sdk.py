"""Replay the frozen two-track diagnostic and 30-track development transfer; score after collection."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from changed_dex_errors import DEV, dex_frames, polar_so3, scoring_data
from exterior_depth_audit import sha
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison
from audit_local_sdk_identity import expected_sources

BENCH = Path("benchmarks/replacements/dense-rgbd-odometry")
HARNESS = BENCH/"replay_dex_observations.py"


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def admitted(cache, work, repo):
    frozen = subprocess.check_output(["git","-C",str(repo),"rev-parse","0857cdb"],text=True).strip()
    if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip() != frozen:
        raise ValueError("unregistered SDK revision")
    panel = json.loads((HERE/"reciprocal-guarded-grasped/grasped.json").read_bytes())
    by_hash = {r["sha256"]:r for r in panel["rows"]}
    catalog = catalog_inputs()
    jobs = []
    for root in sorted((HERE/"zero-credit-diagnostics").glob("2020*")):
        parent = root/"issued.json.gz"
        s = by_hash[sha(parent)]
        key = s["subject"], s["recording"], s["camera"], s["target"]
        folder, spec = catalog[key]
        packet = next((cache/folder/"inputs").glob("*"+load(parent)["archive_sha256"]+".zip"))
        mode = "normal" if folder=="dex-planar-grasp-transfer" else "diagnostic"
        staged = work/mode
        staged.mkdir(exist_ok=True)
        link = staged/"evidencescene"
        if not link.exists():
            link.symlink_to(repo/"evidencescene",target_is_directory=True)
        if link.resolve() != (repo/"evidencescene").resolve():
            raise ValueError("wrong staged SDK")
        # The replay harness resolves its own location to import the adjacent SDK.
        # Keep a real copy of the frozen harness tree so it resolves inside this stage.
        if not (staged/"benchmarks").exists():
            shutil.copytree(cache/"reciprocal-foreground-pose-guarded"/mode/"benchmarks", staged/"benchmarks")
        jobs.append(("diagnostic",key,parent,packet,folder,spec,staged))
    fresh = cache/"dex-reciprocal-foreground-transfer"
    roster = json.loads((DEV/"reciprocal-fresh/roster.json").read_bytes())
    for spec in roster["targets"]:
        key = tuple(spec[k] for k in ("subject","session","camera","target"))
        subject, session, camera, target = key
        parent = fresh/"trajectories/889d891"/subject/session/camera/f"{target}.json.gz"
        jobs.append(("transfer",key,parent,fresh/"inputs"/spec["filename"],fresh.name,spec,repo))
    if len(jobs) != 32:
        raise ValueError("different enrollment")
    return frozen, jobs


def run(cache, work, repo, output):
    work.mkdir(exist_ok=True)
    revision, jobs = admitted(cache,work,repo)
    rows = []
    meshes = {}
    for group, key, parent, packet, folder, spec, staged in jobs:
        subject, session, camera, target = key
        new = work/"trajectories"/group/subject/session/camera/f"{target}.json.gz"
        harness = staged/HARNESS
        old = load(parent)
        if sha(packet)!=old["archive_sha256"] or sha(harness)!=old["implementation"]["python_sources"][HARNESS.name]:
            raise ValueError("unexpected observation or harness")
        if not new.exists():
            while True:
                available = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
                gpu = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
                if int(available.split()[1])>=5767168 and int(gpu.splitlines()[0])>=4096:
                    break
                time.sleep(8)
            env = dict(os.environ,PYTHONPATH=str(staged)+os.pathsep+str(cache/"contact-landmarks/overlay"))
            subprocess.run([sys.executable,str(harness),str(packet),"sdk-cuda",str(target),str(new)],
                           cwd=staged,env=env,check=True)
        raw = load(new)
        expect = {**old["implementation"], "python_sources":expected_sources(repo,revision,harness)}
        if raw["implementation"]!=expect or any(raw[k]!=old[k] for k in ("target","frames","gpu","host_boot_sha256","decoded_inputs_sha256","archive_sha256")):
            raise ValueError(f"unmatched worker {new}")
        print(f"verified {len(rows)+1}/{len(jobs)} {group} {key}",flush=True)
        rows.append((group,key,parent,new,folder,spec))
    scored=[]
    for group,(subject,session,camera,target),parent,new,folder,spec in rows:
        old,raw=load(parent),load(new)
        truth,mesh=scoring_data(cache,folder,subject,session,camera,target,old["frames"],spec,meshes)
        a,b=[full_score(s["poses"],truth,mesh) for s in (old,raw)]
        details=[dex_frames([polar_so3(p) for p in s["poses"]],truth,mesh,m) for s,m in ((old,a),(raw,b))]
        changed=[i for i,(p,q) in enumerate(zip(old["poses"],raw["poses"],strict=True)) if p!=q]
        scored.append(dict(group=group,subject=subject,session=session,camera=camera,target=target,parent=a,trial=b,
                           parent_sha256=sha(parent),candidate_sha256=sha(new),changed=changed,
                           changed_scores=[dict(frame=i,parent=details[0].get(i),trial=details[1].get(i)) for i in changed]))
    fresh=[r for r in scored if r["group"]=="transfer"]
    grouped=publication_comparison(((r["subject"],r["session"],r["parent"],r["trial"]) for r in fresh),
                                   {(r["subject"],r["session"]) for r in fresh})
    output.mkdir(exist_ok=True)
    with tarfile.open(output/"trajectories.tar.gz","w:gz") as arc:
        for group,key,parent,new,_,_ in rows:
            for arm,source in (("parent",parent),("candidate",new)):
                arc.add(source,arcname=arm+"/"+str(new.relative_to(work/"trajectories")))
    (output/"verified.json").write_text(json.dumps(dict(candidate=revision,rows=scored,transfer=grouped),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","work","repo","output"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
