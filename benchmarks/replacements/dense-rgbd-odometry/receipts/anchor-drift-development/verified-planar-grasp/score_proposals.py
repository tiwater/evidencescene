"""Independently score gap proposals after sensor-only prediction on every registered target."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import yaml
from analyze_dex_paired_coverage import pose_geometry
from audit_development_poses import independent_score
from publication_comparison import publication_comparison
from qualify import polar_so3
from score_dex_pair import MODELS


def evaluate(data, paired, proposals):
    scored = json.loads((paired / "rows.json").read_text())
    index = {(r["subject"], r["session"], r["camera"], r["target"]): r for r in scored}
    samples = json.loads(proposals.read_text())
    if len(samples) != len(scored):
        raise ValueError("incomplete roster")
    changes = []
    parts = []
    original = []
    per_track = []
    with tarfile.open(paired / "paired-tracks.tar.gz") as trajectories:
        for item in samples:
            key = [item[k] for k in ("subject", "session", "camera")]
            sub, act, cam = key
            target = item["target"]
            row = index.pop((*key, target))
            blob = trajectories.extractfile(
                f"results/candidate/{'--'.join(key)}/{target}.json.gz"
            ).read()
            if hashlib.sha256(blob).hexdigest() != row["trajectory_sha256"]["sdk-cuda"]:
                raise ValueError(target)
            prior = json.loads(gzip.decompress(blob))["poses"]
            result = prior.copy()
            mesh = np.loadtxt(data / "models" / MODELS[target - 1] / "points.xyz")
            center = np.r_[mesh.mean(0), 1]
            axis = np.linalg.eigh(np.cov(mesh.T))[1][:, -1]
            with tarfile.open(data / "data" / sub / (act + ".tar")) as tar:
                slot = yaml.safe_load(tar.extractfile("meta.yml"))["ycb_ids"].index(
                    target
                )
                refs = []
                for i in range(len(prior)):
                    with np.load(
                        io.BytesIO(tar.extractfile(f"{cam}/labels_{i:06d}.npz").read())
                    ) as f:
                        r = f["pose_y"][slot]
                    refs.append(np.vstack((r, [0, 0, 0, 1])) if r.any() else None)
            for d in item["gaps"]:
                i = d["frame"]
                p = d["proposal"]
                if prior[i] is not None:
                    raise ValueError("gap proposal overwrote a preceding SDK output")
                if p is None:
                    continue
                result[i] = p
                sample = dict(
                    subject=sub,
                    session=act,
                    camera=cam,
                    target=target,
                    frame=i,
                    anchors=d["verified_anchors"],
                )
                if (
                    i
                    and refs[i] is not None
                    and prior[0] is not None
                    and refs[0] is not None
                ):
                    gauge = np.linalg.solve(polar_so3(prior[0]), polar_so3(refs[0]))
                    diff = pose_geometry(
                        polar_so3(p) @ gauge, polar_so3(refs[i]), center, axis
                    )
                    sample.update(
                        centroid_mm=float(diff[0]),
                        rotation_deg=float(diff[1]),
                        centroid_residual_camera_mm=(
                            1000
                            * ((polar_so3(p) @ gauge - polar_so3(refs[i])) @ center)[:3]
                        ).tolist(),
                    )
                changes.append(sample)
            if row["status"] == "scored":
                before, after = [
                    independent_score(t, refs, mesh) for t in (prior, result)
                ]
                for k in ("auc", "published", "denominator", "over90"):
                    if abs(before[k] - row["sdk-cuda"][k]) > 1e-7:
                        raise ValueError("original score discrepancy")
                original.append((sub, act, row["bundletrack"], before))
                parts.append((sub, act, row["bundletrack"], after))
                per_track.append(
                    dict(
                        subject=sub,
                        session=act,
                        camera=cam,
                        target=target,
                        before=before,
                        after=after,
                    )
                )
    records = {(r["subject"], r["session"]) for r in scored}
    return dict(
        proposals_sha256=hashlib.sha256(proposals.read_bytes()).hexdigest(),
        changes=changes,
        tracks=per_track,
        previous_vs_native=publication_comparison(original, records),
        candidate_vs_native=publication_comparison(parts, records),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "paired", "proposals", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.data, a.paired, a.proposals), indent=2) + "\n"
    )
