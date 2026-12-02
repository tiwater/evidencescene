"""Independently recompute ADD AUC from both archived trajectories on all 28 development conditions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "competitors/2026-11-21-public-suite"))
from suite_common import (YCB_SPEC_BY_ID, default_paths, load_laval_reference, load_obj_vertices,
                          load_ycb_gt_poses, load_ycb_sequence_stems, polar_so3, sample_mesh_surface_points)


def read(path):
    return json.loads(path.read_bytes())


def independent_score(trajectory, references, mesh):
    if len(trajectory) != len(references) or references[0] is None:
        raise ValueError("frame order or initial ground truth unavailable")
    valid = [i for i, pose in enumerate(references) if i and pose is not None]
    first = trajectory[0]
    points = np.vstack([mesh.T, np.ones(len(mesh))])
    initial_cloud = references[0] @ points
    credits = []
    severe = 0
    if first is not None:
        for i in valid:
            if trajectory[i] is None:
                continue
            # Express a physical point in the first camera, apply estimated
            # camera motion, then compare to its independently annotated position.
            motion = np.asarray(trajectory[i]) @ np.linalg.inv(first)
            predicted = motion[:3] @ initial_cloud
            target = references[i][:3] @ points
            distance = np.sqrt(np.sum(np.square(predicted - target), axis=0)).mean()
            credits.append(max(0., 1. - 10. * distance))
            rotation = motion[:3,:3] @ references[0][:3,:3]
            severe += int(np.trace(rotation.T @ references[i][:3,:3]) < 1.)
    return dict(auc=sum(credits)/len(valid), denominator=len(valid), published=len(credits), over90=severe)


def native(path, suite):
    rows = read(path)
    rows = rows if suite else rows["records"]
    if not suite and [r["index"] for r in rows] != list(range(len(rows))):
        raise ValueError("native trajectory out of order")
    field = "pose" if suite else "camera_from_object"
    return [polar_so3(r[field]) if r["status"] == "candidate" and r[field] is not None
            and (suite or r["native_entry_calls"] == 1) else None for r in rows]


def verify(folder, refs, points, source, suite=False):
    expected = read(folder/"score.json")
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected["baseline_sha256"]:
        raise ValueError(f"native source changed for {folder}")
    candidate = json.loads(gzip.decompress((folder/"poses.json.gz").read_bytes()))
    report = {}
    for arm, stream in (("candidate", candidate), ("bundletrack", native(source, suite))):
        result = independent_score(stream, refs, points)
        for k, v in result.items():
            if abs(v - expected[arm][k]) > (1e-8 if k == "auc" else 0):
                raise ValueError((folder, arm, k, v, expected[arm][k]))
        report[arm] = result
    return report


def run(options, evaluate_case=verify):
    root = options.receipt
    resources = options.datasets/"artifacts"
    papers = options.datasets/"docs/papers"
    reports = {}
    paths = default_paths()
    native_cache = paths["run_cache"]/"composed-native"
    for scene in ("clock-hard","clock-full","cookiejar"):
        folder = root/scene
        frames = read(folder/"score.json")["candidate"]["denominator"] + 1
        refs, mesh = load_laval_reference(paths["laval_root"]/scene, frames)
        pts = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
        reports[scene] = evaluate_case(folder, refs, pts, native_cache/"laval-sam2"/scene/"results.json", True)
    for folder in sorted((root/"ycb").glob("*/*")):
        scene, masks = folder.parent.name, folder.name
        spec = YCB_SPEC_BY_ID[scene]
        data = paths["ycb_root"]/spec.seq_id
        stems = load_ycb_sequence_stems(data)
        refs = load_ycb_gt_poses(data,stems)
        mesh = load_obj_vertices(paths["ycb_root"]/"models"/spec.mesh_relpath)
        reports[str(folder.relative_to(root))] = evaluate_case(folder,refs,mesh,native_cache/("ycb-"+masks)/scene/"results.json",True)
    dex = resources/"public-benchmark-dexycb-20261029"
    for folder in [*sorted((root/"dex").iterdir()),root/"mug"]:
        mug = folder.name == "mug"
        data = dex/("subject02-first-camera" if mug else "second-camera")
        meta = read(data/"receipt.json")
        model = "025_mug" if mug else folder.name
        obj = {"002_master_chef_can":1,"024_bowl":13,"035_power_drill":15,"025_mug":14}[model]
        slot = meta["ycb_ids"].index(obj)
        archive = papers/("dexycb-subject02-development-20261029" if mug else "dexycb-multiobject-development-20261029")
        source = archive/"runs"/("bundletrack" if mug else "bundletrack-"+str(obj))/"results.json"
        pts = (trimesh.load(dex/"models-025-mug/textured_simple.obj",process=False,maintain_order=True).vertices
               if mug else np.loadtxt(options.dex_models/model/"points.xyz"))
        refs = []
        for name in sorted(data.glob("labels_*.npz")):
            with np.load(name, allow_pickle=False) as label:
                r = label["pose_y"][slot]
            refs.append(np.vstack((r, [0,0,0,1])) if r.any() else None)
        reports[str(folder.relative_to(root))] = evaluate_case(folder, refs, pts, source)
    data = resources/"public-benchmark-ycbm-20261029"
    for suffix in ("start1","wood-start1","scene2-cracker"):
        native_dir = papers/"ycbm-moving-camera-development-20261029/runs"/("bundletrack-"+suffix)
        meta = read(native_dir/"input-receipt.json")
        model = meta["object_class"]
        folder = root/"ycbm"/model
        with tarfile.open(data/"ycb_models_aligned_cm.tar.gz") as tar:
            raw = tar.extractfile(f"ycb_models_aligned_cm/{model}/google_16k/textured.obj").read()
        pts = np.asarray([line.split()[1:4] for line in raw.splitlines() if line.startswith(b"v ")],float)/100
        mapping = {meta["trajectory"]+f"{r['original_index']:06d}.json":i for i,r in enumerate(meta["frames"])}
        refs = [None]*len(mapping)
        seen = set()
        with tarfile.open(data/"realsense_r200_annotations.tar.gz","r|gz") as tar:
            for member in tar:
                if member.name not in mapping: continue
                i = mapping[member.name]
                seen.add(i)
                raw = tar.extractfile(member).read()
                assert hashlib.sha256(raw).hexdigest() == meta["frames"][i]["annotation_sha256"]
                for obj in json.loads(raw)["objects"]:
                    if obj["class"] == model:
                        t = np.asarray(obj["pose_transform_permuted"],float).T.copy()
                        t[:3,:3] = t[:3,:3] @ [[0,0,1],[1,0,0],[0,-1,0]]
                        t[:3,3] *= .01
                        refs[i] = polar_so3(t)
        assert len(seen) == len(refs)
        reports["ycbm/"+model] = evaluate_case(folder,refs,pts,native_dir/"results.json")
    if len(reports)!=28: raise ValueError("expected all 28 named development conditions")
    options.output.write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")
    print("Verified",len(reports),"conditions in both arms")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt","datasets","dex_models","output"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
