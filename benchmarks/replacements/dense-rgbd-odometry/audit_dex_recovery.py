"""Verify a development recovery change against both archived SDK trajectories."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import yaml

from analyze_dex_paired_coverage import pose_geometry, summarize_geometry
from audit_development_poses import independent_score
from qualify import polar_so3
from score_dex_pair import MODELS


def audit(data, receipt):
    scored = json.loads((receipt / "summary.json").read_text())["rows"]
    index = {(r["subject"], r["session"], r["camera"], r["target"]): r for r in scored}
    samples = []
    tracks = []
    with tarfile.open(receipt / "candidate-tracks.tar.gz") as new, tarfile.open(receipt / "control-tracks.tar.gz") as old:
        for clip in json.loads((data / "plan.json").read_text()):
            subject, session, camera = (clip[k] for k in ("subject", "session", "camera"))
            with tarfile.open(data / "data" / subject / (session + ".tar")) as labels:
                metadata = yaml.safe_load(labels.extractfile("meta.yml"))
                truth = []
                for i in range(clip["frames"]):
                    with np.load(io.BytesIO(labels.extractfile(f"{camera}/labels_{i:06d}.npz").read()), allow_pickle=False) as f:
                        truth.append(f["pose_y"])
            for target in clip["objects"]:
                slot = metadata["ycb_ids"].index(target)
                reference = [np.vstack((frame[slot], [0, 0, 0, 1])) if frame[slot].any() else None for frame in truth]
                mesh = np.loadtxt(data / "models" / MODELS[target - 1] / "points.xyz")
                center = np.r_[mesh.mean(0), 1.]
                axis = np.linalg.eigh(np.cov(mesh.T))[1][:, -1]
                row = index.pop((subject, session, camera, target))
                paths = []
                decoded = None
                for arm, archive in (("control", old), ("candidate", new)):
                    contents = archive.extractfile(f"{subject}/{session}/{camera}/{target}.json.gz").read()
                    if hashlib.sha256(contents).hexdigest() != row[arm]["trajectory_sha256"]:
                        raise ValueError("archived trajectory digest differs from the registered score")
                    track = json.loads(gzip.decompress(contents))
                    if decoded is not None and decoded != track["decoded_inputs_sha256"]:
                        raise ValueError("SDKs received different observations")
                    decoded = track["decoded_inputs_sha256"]
                    if track["archive_sha256"] != Path(clip["filename"]).stem.rsplit("-", 1)[1]:
                        raise ValueError("unexpected input archive")
                    poses = track["poses"]
                    reproduced = independent_score(poses, reference, mesh)
                    if any(reproduced[k] != row[arm][k] for k in ("denominator", "published", "over90")) or not np.isclose(
                        reproduced["auc"], row[arm]["auc"], rtol=0, atol=1e-9
                    ):
                        raise ValueError(f"{session}/{camera}/{target} {arm}: recomputed {reproduced}, archived {row[arm]}")
                    paths.append(poses)
                before, after = paths
                removed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a is not None and b is None]
                changed = [i for i, (a, b) in enumerate(zip(before, after)) if a is not None and b is not None and a != b]
                added = [i for i, (a, b) in enumerate(zip(before, after)) if a is None and b is not None]
                errors = []
                if after[0] is not None and reference[0] is not None:
                    gauge = np.linalg.solve(polar_so3(after[0]), polar_so3(reference[0]))
                    for i in added:
                        if i and reference[i] is not None:
                            errors.append(pose_geometry(polar_so3(after[i]) @ gauge, polar_so3(reference[i]), center, axis))
                revised_geometry = []
                if changed and reference[0] is not None and before[0] is not None and after[0] is not None:
                    gauges = [np.linalg.solve(polar_so3(stream[0]), polar_so3(reference[0]))
                              for stream in (before, after)]
                    for i in changed:
                        if not i or reference[i] is None:
                            continue
                        sample = dict(index=i)
                        frame_truth = polar_so3(reference[i])
                        for arm, stream, gauge in zip(("before", "after"), (before, after), gauges):
                            estimate = polar_so3(stream[i]) @ gauge
                            centroid, rotation, _ = pose_geometry(estimate, frame_truth, center, axis)
                            difference = estimate - frame_truth
                            add = np.linalg.norm(mesh @ difference[:3, :3].T + difference[:3, 3], axis=1).mean()
                            sample[arm] = dict(centroid_mm=float(centroid), rotation_deg=float(rotation),
                                               add_mm=float(1000 * add))
                        revised_geometry.append(sample)
                samples.extend(errors)
                tracks.append(dict(subject=subject, recording=session, camera=camera, target=target, grasped=row["grasped"],
                                   new_indices=added, removed_indices=removed, changed_indices=changed,
                                   new_pose_geometry=summarize_geometry(errors),
                                   **({"revised_pose_geometry": revised_geometry} if revised_geometry else {})))
    if index:
        raise ValueError("registered rows missing from observation plan")
    return dict(tracks=tracks, new_pose_geometry=summarize_geometry(samples),
                added_raw=sum(len(r["new_indices"]) for r in tracks),
                removed_raw=sum(len(r["removed_indices"]) for r in tracks),
                changed_existing_raw=sum(len(r["changed_indices"]) for r in tracks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.data, args.receipt)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "tracks"}))
