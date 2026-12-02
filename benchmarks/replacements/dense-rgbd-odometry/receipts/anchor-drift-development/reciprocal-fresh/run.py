"""Freeze, replay and independently score eight prospectively selected public DexYCB clips."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import yaml

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2]
REPO = BENCH.parents[2]
sys.path.insert(0, str(BENCH))
from audit_local_sdk_identity import expected_sources
from cache_dex_s0 import digest
from publication_comparison import publication_comparison
from score_dex_pair import MODELS

ARMS = {"cf6dd35": "published-gauge-continuity", "889d891": "reciprocal-foreground-pose-guarded"}
HARNESS = Path("benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py")


def lock_inputs(work):
    plan = json.loads((work/"plan.json").read_bytes())
    enrolled = []
    for row in plan:
        subject, session, camera = row["subject"], row["session"], row["camera"]
        manifest = json.loads((work/"data"/subject/"manifest.json").read_bytes())
        if (manifest["cohort"]!="reciprocal-foreground-transfer" or len(manifest["skipped_actions"])!=15
            or session not in manifest["actions"] or camera not in ("836212060125","932122060857")
            or subject not in ("20200709-subject-01","20200813-subject-02")):
            raise ValueError("outside registered fresh cohort")
        shard = work/"data"/subject/(session+".tar")
        if digest(shard)!=manifest["actions"][session]:
            raise ValueError("publisher action digest differs")
        with tarfile.open(shard) as z:
            meta=yaml.safe_load(z.extractfile("meta.yml"))
        packet = work/"inputs"/row["filename"]
        sha=digest(packet)
        if (not packet.stem.endswith(sha) or row["objects"]!=meta["ycb_ids"]
            or row["frames"]!=meta["num_frames"]):
            raise ValueError("observation-only packet admission failed")
        for target in row["objects"]:
            enrolled.append(dict(subject=subject, session=session, camera=camera, target=target,
                                 grasped=(target==row["objects"][meta["ycb_grasp_ind"]]),
                                 frames=row["frames"], filename=row["filename"], archive_sha256=sha,
                                 model_sha256=digest(work/"models"/MODELS[target-1]/"points.xyz"),
                                 action_sha256=manifest["actions"][session]))
    if len({(e["subject"],e["session"],e["camera"]) for e in enrolled})!=8 or len(enrolled)!=30:
        raise ValueError("incomplete fresh roster")
    sdk = {arm:subprocess.check_output(["git","-C",str(REPO),"rev-parse",arm],text=True).strip() for arm in ARMS}
    return dict(arms=sdk, targets=enrolled)


def output_name(row):
    return Path(row["subject"])/row["session"]/row["camera"]/(str(row["target"])+".json.gz")


def checkout(arm):
    return REPO.parent/("evidencescene-"+ARMS[arm])


def resources_ready():
    gpu = int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])
    lines=Path("/proc/meminfo").read_text().splitlines()
    avail=int(next(line for line in lines if line.startswith("MemAvailable:")).split()[1])
    return gpu>=4096 and avail>=5767168


def replay(work, roster):
    cache=work.parent
    with (work/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for i,row in enumerate(roster["targets"]):
            arms=list(ARMS) if i%2==0 else list(reversed(ARMS))
            pair=[]
            for arm in arms:
                repo=checkout(arm)
                if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()!=roster["arms"][arm]:
                    raise ValueError("checkout differs from prospective lock")
                out=work/"trajectories"/arm/output_name(row)
                if not out.exists():
                    while not resources_ready():
                        time.sleep(8)
                    env=dict(os.environ,PYTHONPATH=str(repo)+os.pathsep+str(cache/"contact-landmarks/overlay"))
                    subprocess.run([sys.executable,str(repo/HARNESS),str(work/"inputs"/row["filename"]),
                                    "sdk-cuda",str(row["target"]),str(out)],cwd=repo,env=env,check=True)
                raw=json.loads(gzip.decompress(out.read_bytes()))
                if (raw["archive_sha256"]!=row["archive_sha256"] or raw["frames"]!=row["frames"] or raw["target"]!=row["target"]
                    or raw["implementation"]["python_sources"]!=expected_sources(repo,roster["arms"][arm],repo/HARNESS)):
                    raise ValueError("wrong worker, stream or roster")
                pair.append(raw)
            for k in ("decoded_inputs_sha256","gpu","host_boot_sha256"):
                if pair[0][k]!=pair[1][k]:
                    raise ValueError(f"pair mismatch {k}")
            print(f"verified pair {i+1}/{len(roster['targets'])} {output_name(row)}",flush=True)


def score(work, roster):
    sys.path.insert(0,str(HERE.parent/"depth-intervention"))
    sys.path.insert(0,str(HERE.parent/"moving-camera/native-development/shared-start-errors"))
    from score_transfer import full_score, scoring_data
    from audit_metric_panel import verify_stream
    from changed_dex_errors import dex_frames, polar_so3
    meshes={}
    rows=[]
    for meta in roster["targets"]:
        name=output_name(meta)
        packets=[work/"trajectories"/arm/name for arm in ARMS]
        raw=[json.loads(gzip.decompress(f.read_bytes())) for f in packets]
        truth,mesh=scoring_data(work.parent,work.name,meta["subject"],meta["session"],meta["camera"],meta["target"],meta["frames"],meta,meshes)
        scores=[full_score(x["poses"],truth,mesh) for x in raw]
        added=verify_stream(*raw)
        detail=dex_frames([polar_so3(p) for p in raw[1]["poses"]],truth,mesh,scores[1]) if added else {}
        rows.append(dict(stream=str(name),subject=meta["subject"],session=meta["session"],grasped=meta["grasped"],
                         parent=scores[0],candidate=scores[1],sha256=[digest(f) for f in packets],
                         added=added,added_scored=[detail[i] for i in added if i in detail]))
    def compare(group):
        records = ((r["subject"],r["session"],r["parent"],r["candidate"]) for r in group)
        return publication_comparison(records, {(r["subject"],r["session"]) for r in group})
    return dict(arms=roster["arms"],rows=rows,all=compare(rows),
                grasped=compare([r for r in rows if r["grasped"]]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("action",choices=("lock","replay","score"))
    args=p.parse_args()
    if args.action=="lock":
        print(json.dumps(lock_inputs(args.work),indent=2,allow_nan=False))
    else:
        roster=json.loads((HERE/"roster.json").read_bytes())
        if args.action=="replay":
            replay(args.work,roster)
        else:
            print(json.dumps(score(args.work,roster),indent=2,allow_nan=False))
