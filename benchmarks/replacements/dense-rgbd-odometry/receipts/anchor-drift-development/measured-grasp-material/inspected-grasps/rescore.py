"""Rescore six opened development streams from the publisher annotations and meshes."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[3]
sys.path.insert(0, str(BENCH))
from analyze_dex_paired_coverage import pose_geometry
from audit_development_poses import independent_score
from qualify import polar_so3
from score_dex_pair import MODELS


def compare(cache):
    prior = HERE.parents[1] / "grasp-shape-consensus/inspected-grasps/sdk-shape-consensus-tracks.tar.gz"
    clips = {}
    for cohort in ("dex-integrated-recovery", "dex-sparse-origin"):
        root = cache / cohort
        for clip in json.loads((root / "plan.json").read_text()):
            clips[clip["session"], clip["camera"]] = root, clip
    scores = []
    with tarfile.open(prior) as control, tarfile.open(HERE / "candidate-tracks.tar.gz") as candidate:
        keys = {name.removeprefix("sdk-shape-consensus-") for name in control.getnames()}
        assert set(candidate.getnames()) == keys and len(keys) == 6
        for name in sorted(keys):
            session, camera, target = name.removesuffix(".json.gz").split("-")
            root, clip = clips[session, camera]
            target = int(target)
            meshes = np.loadtxt(root / "models" / MODELS[target-1] / "points.xyz")
            center = np.r_[meshes.mean(axis=0), 1.]
            axis = np.linalg.eigh(np.cov(meshes.T))[1][:, -1]
            refs = []
            with tarfile.open(root / "data" / clip["subject"] / (session + ".tar")) as labels:
                slot = yaml.safe_load(labels.extractfile("meta.yml"))["ycb_ids"].index(target)
                for i in range(clip["frames"]):
                    raw = labels.extractfile(f"{camera}/labels_{i:06d}.npz").read()
                    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                        pose = f["pose_y"][slot]
                        refs.append(np.vstack((pose, [0, 0, 0, 1])) if pose.any() else None)
            result = dict(session=session, camera=camera, target=target)
            observations = []
            paths = []
            for arm, raw in (("control", control.extractfile("sdk-shape-consensus-"+name).read()),
                             ("candidate", candidate.extractfile(name).read())):
                stream = json.loads(gzip.decompress(raw))
                assert stream["target"] == target and stream["frames"] == len(refs)
                assert stream["archive_sha256"] == Path(clip["filename"]).stem.rsplit("-", 1)[1]
                observations.append(stream["decoded_inputs_sha256"])
                paths.append(stream["poses"])
                result[arm] = dict(trajectory_sha256=hashlib.sha256(raw).hexdigest(),
                                   **independent_score(paths[-1], refs, meshes))
            assert observations[0] == observations[1]
            result["decoded_inputs_sha256"] = observations[0]
            gauge = np.linalg.solve(polar_so3(paths[1][0]), polar_so3(refs[0]))
            result["revised_or_removed"] = []
            result["new"] = []
            for i, (old, new) in enumerate(zip(*paths, strict=True)):
                if old == new:
                    continue
                if old is not None:
                    result["revised_or_removed"].append(i)
                elif refs[i] is not None:
                    metric = pose_geometry(polar_so3(new) @ gauge, polar_so3(refs[i]), center, axis)
                    result["new"].append(dict(frame=i, centroid_mm=metric[0], rotation_deg=metric[1]))
            scores.append(result)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_cache", type=Path)
    print(json.dumps(compare(parser.parse_args().data_cache), indent=2, allow_nan=False))
