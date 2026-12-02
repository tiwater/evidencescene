"""Run the fresh development cohort against native on a dedicated, previously admitted T4."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import tarfile

from run import BENCH, HERE, REPO
sys.path.insert(0,str(BENCH/"receipts/publication-e88bf9c"))
from collect_colab import Runtime, package
from frozen_pose_workers import freeze
from publication_pair import checksum, verify_packet
from publication_comparison import publication_comparison


def prepare(work):
    plan=json.loads((HERE/"roster.json").read_bytes())
    original=json.loads((BENCH/"receipts/publication-e88bf9c/workers.json").read_bytes())
    lock=freeze(REPO,plan["arms"]["889d891"],original["harness_revision"],original)
    if lock["workers"]["bundletrack"]["native"]!=original["workers"]["bundletrack"]["native"]:
        raise ValueError("native comparator changed")
    index={}
    for r in plan["targets"]:
        name=r["filename"]
        if name not in index:
            index[name]=dict(dataset="dex-s0",cohort="fresh_development_subjects_01_02",
                             subject=r["subject"],session=r["session"],camera=r["camera"],
                             file=name,sha256=r["archive_sha256"],frames=r["frames"],targets=[])
        index[name]["targets"].append(r["target"])
    clips=list(index.values())
    dest=work/"cloud"
    dest.mkdir(exist_ok=True)
    (dest/"workers.json").write_text(json.dumps(lock,sort_keys=True,indent=2)+"\n")
    (dest/"observations.json.gz").write_bytes(gzip.compress(json.dumps(dict(clips=clips),sort_keys=True).encode(),mtime=0))
    worker=package(dest,lock,assets=dest)
    return clips,lock,dest,worker


def evaluate(work, clips, lock, pairs):
    sys.path.insert(0,str(HERE.parent/"depth-intervention"))
    from score_transfer import full_score,scoring_data
    plan=json.loads((HERE/"roster.json").read_bytes())
    targets={(r["archive_sha256"],r["target"]):r for r in plan["targets"]}
    rows,meshes=[],{}
    for clip in clips:
        for target in clip["targets"]:
            meta=targets[clip["sha256"],target]
            file=pairs/(clip["sha256"]+"-"+str(target)+".tar")
            receipt=verify_packet(file,clip,target,lock)
            truth,mesh=scoring_data(work.parent,work.name,meta["subject"],meta["session"],meta["camera"],
                                    target,meta["frames"],meta,meshes)
            row=dict(subject=meta["subject"],session=meta["session"],camera=meta["camera"],target=target,
                     grasped=meta["grasped"],pair_sha256=checksum(file),boot=receipt["boot"])
            with tarfile.open(file) as archive:
                for arm in ("sdk-cuda","bundletrack"):
                    raw=json.loads(gzip.decompress(archive.extractfile(arm+".json.gz").read()))
                    row[arm]=dict(score=full_score(raw["poses"],truth,mesh),gpu=raw["gpu"],
                                  timing={k:raw[k] for k in ("stream_elapsed_s","cold_start_to_first_output_s","gpu_usage","peak_rss_kib","update_ms")})
            rows.append(row)
    def comparison(group):
        return publication_comparison(((r["subject"],r["session"],r["bundletrack"]["score"],r["sdk-cuda"]["score"]) for r in group),
                                      {(r["subject"],r["session"]) for r in group})
    return dict(development_only=True,all=comparison(rows),grasped=comparison([r for r in rows if r["grasped"]]),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("action",choices=("prepare","collect","score"))
    p.add_argument("--session")
    p.add_argument("--cli",default="colab")
    args=p.parse_args()
    clips,lock,dest,worker=prepare(args.work)
    pair_dir=dest/"pairs"
    pair_dir.mkdir(exist_ok=True)
    sha=checksum(worker)
    if args.action=="collect":
        if not args.session:
            p.error("supply an admitted independent T4 session")
        vm=Runtime(args.cli,args.session)
        vm.stage(worker,sha)
        for clip in clips:
            vm.run(clip,sha,args.work/"inputs",pair_dir,lock)
    elif args.action=="score":
        print(json.dumps(evaluate(args.work,clips,lock,pair_dir),indent=2,allow_nan=False))
    else:
        print(sha,len(clips),sum(len(c["targets"]) for c in clips))
