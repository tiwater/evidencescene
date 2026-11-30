"""Independently rescore archived development trajectories from original YCB-M labels and mesh vertices."""

import argparse
import gzip
import hashlib
import json
import re
import tarfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from audit_development_poses import independent_score, polar_so3
from cache_dex_s0 import digest


def audit(receipts, candidate, archives):
    split = json.loads((Path(__file__).parent / "receipts/ycbm-scene-split.json").read_text())
    scenes = sorted(p.name for p in receipts.iterdir() if (p / (candidate+"-score.json")).is_file())
    if not scenes or not set(scenes) <= set(split["partitions"]["development"]):
        raise ValueError("expected only registered development recordings")
    annotation = archives / "realsense_r200_annotations.tar.gz"
    if digest(annotation) != split["annotation_archive_sha256"]:
        raise ValueError("original annotation archive digest mismatch")
    truth = {s: {} for s in scenes}
    with tarfile.open(annotation, "r|gz") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if len(parts) != 4 or parts[1] not in truth or parts[2] != "trajectory":
                continue
            if not member.isfile() or not re.fullmatch(r"\d{6}\.json", parts[3]):
                continue
            frame = int(parts[3][:6])
            if frame in truth[parts[1]]:
                raise ValueError("duplicate annotation")
            objects = {}
            for obj in json.load(archive.extractfile(member))["objects"]:
                if obj["class"] in objects:
                    raise ValueError("ambiguous object in frame")
                pose = np.array(obj["pose_transform_permuted"], dtype=float).T.copy()
                pose[:3,:3] = pose[:3,:3][:,[1,2,0]] * np.array([1,-1,1])
                pose[:3,3] *= .01
                objects[obj["class"]] = polar_so3(pose)
            truth[parts[1]][frame] = objects

    reports, meshes = {}, {}
    with tarfile.open(archives / "ycb_models_aligned_cm.tar.gz") as models:
        for scene in scenes:
            n = split["frame_counts"][scene]
            if set(truth[scene]) != set(range(n)):
                raise ValueError(f"incomplete reference frames for {scene}")
            rows = json.loads((receipts/scene/(candidate+"-score.json")).read_text())
            reports[scene] = {}
            with ExitStack() as stack:
                packs = {arm: stack.enter_context(tarfile.open(receipts/scene/(name+"-tracks.tar")))
                         for arm,name in (("candidate",candidate),("control","control"))}
                expected = {r["object"]+".json.gz" for r in rows}
                if len(expected) != len(rows) or any(set(p.getnames()) != expected for p in packs.values()):
                    raise ValueError("archive and score target rosters differ")
                for row in rows:
                    obj, first = row["object"], row["first_visible"]
                    report = {}
                    for arm, pack in packs.items():
                        packed = pack.extractfile(obj+".json.gz").read()
                        if hashlib.sha256(packed).hexdigest() != row[arm+"_sha256"]:
                            raise ValueError("trajectory digest mismatch")
                        r = json.loads(gzip.decompress(packed))
                        if (r["frames"],r["scene"],r["object"],r["first_visible"]) != (n,scene,obj,first):
                            raise ValueError("trajectory identity mismatch")
                        if first is None:
                            if any(p is not None for p in r["poses"]):
                                raise ValueError("pose on never-visible target")
                            continue
                        references = [truth[scene][i].get(obj) for i in range(first,n)]
                        if references[0] is None:
                            if row["status"] != "missing_initial_reference":
                                raise ValueError("absent reference at initialization")
                            continue
                        if obj not in meshes:
                            raw = models.extractfile(f"ycb_models_aligned_cm/{obj}/google_16k/textured.obj").read()
                            points = [line.split()[1:4] for line in raw.splitlines() if line.startswith(b"v ")]
                            meshes[obj] = hashlib.sha256(raw).hexdigest(), np.asarray(points,dtype=float)*.01
                        sha, mesh = meshes[obj]
                        if sha != row["model_sha256"]:
                            raise ValueError("geometry digest mismatch")
                        trajectory = [polar_so3(p) if p is not None else None for p in r["poses"][first:]]
                        score = independent_score(trajectory,references,mesh)
                        for key,value in score.items():
                            if abs(value-row[arm][key]) > (1e-8 if key=="auc" else 0):
                                raise ValueError((scene,obj,arm,key,value,row[arm][key]))
                        report[arm] = score
                    reports[scene][obj] = report or {"status": row["status"]}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts",type=Path)
    parser.add_argument("candidate")
    parser.add_argument("archives",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    results = audit(args.receipts,args.candidate,args.archives)
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(f"Verified {len(results)} recordings")
