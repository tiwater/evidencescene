"""Attribute a matched DexYCB AUC difference to jointly and individually published poses."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
import tarfile

import numpy as np
import yaml

from qualify import polar_so3, score
from score_dex_pair import MODELS


def pose_geometry(pose, truth, center, axis):
    center_distance = np.linalg.norm((pose[:3] - truth[:3]) @ center)
    angle = np.degrees(np.arccos(np.clip((np.trace(pose[:3, :3].T @ truth[:3, :3]) - 1) / 2, -1, 1)))
    # Preserve the sign of the same model axis across frames. A 180-degree
    # reversal of an elongated object is a real discrepancy in this diagnostic.
    axis_angle = np.degrees(np.arccos(np.clip((pose[:3, :3] @ axis) @ (truth[:3, :3] @ axis), -1, 1)))
    return center_distance * 1000, angle, axis_angle


def summarize_geometry(measurements):
    if not measurements:
        return None
    values = np.asarray(measurements)
    return dict(count=len(values), over90=int((values[:, 1] > 90).sum()),
                centroid_over100mm=int((values[:, 0] > 100).sum()),
                p95_centroid_mm=float(np.percentile(values[:, 0], 95)),
                median_centroid_mm=float(np.median(values[:, 0])),
                median_rotation_deg=float(np.median(values[:, 1])),
                median_longest_axis_deg=float(np.median(values[:, 2])))


def analyze(data, receipt, geometry=False):
    paired_rows = json.loads((receipt / "rows.json").read_text())
    expected = json.loads((receipt / "summary.json").read_text())
    components = []
    with tarfile.open(receipt / "paired-tracks.tar.gz", "r:gz") as bundle:
        for row in paired_rows:
            key = [row[name] for name in ("subject", "session", "camera")]
            subject, action, camera = key
            target = row["target"]
            if row["status"] != "scored":
                continue
            with tarfile.open(data / "data" / subject / (action + ".tar")) as recording:
                metadata = yaml.safe_load(recording.extractfile("meta.yml"))
                slot = metadata["ycb_ids"].index(target)
                references = []
                for index in range(metadata["num_frames"]):
                    raw = recording.extractfile(
                        f"{camera}/labels_{index:06}.npz"
                    ).read()
                    with np.load(io.BytesIO(raw), allow_pickle=False) as frame:
                        ref = frame["pose_y"][slot]
                    references.append(
                        np.vstack((ref, [0, 0, 0, 1])) if ref.any() else None
                    )
            model = data / "models" / MODELS[target - 1] / "points.xyz"
            if hashlib.sha256(model.read_bytes()).hexdigest() != row["model_sha256"]:
                raise ValueError("object model differs from the matched run")
            vertices = np.loadtxt(model)
            valid = [i for i, value in enumerate(references) if value is not None]
            if not valid or valid[0] != 0:
                raise ValueError("scored track lacks its initial reference")
            truth = [references[i] for i in valid]
            poses = {}
            for folder, backend in (
                ("candidate", "sdk-cuda"),
                ("control", "bundletrack"),
            ):
                path = f"results/{folder}/{'--'.join(key)}/{target}.json.gz"
                packed = bundle.extractfile(path).read()
                if (
                    hashlib.sha256(packed).hexdigest()
                    != row["trajectory_sha256"][backend]
                ):
                    raise ValueError(f"trajectory digest mismatch for {path}")
                track = json.loads(gzip.decompress(packed))["poses"]
                poses[backend] = [polar_so3(track[i]) for i in valid]
            counts, effects, geometry_by_group = {}, {}, {}
            if geometry:
                center = np.r_[vertices.mean(axis=0), 1.]
                eigenvalues, axes = np.linalg.eigh(np.cov(vertices.T))
                axis = axes[:, -1]

            for name, present in (
                ("both", (True, True)),
                ("sdk_only", (True, False)),
                ("native_only", (False, True)),
                ("neither", (False, False)),
            ):
                indices = [
                    i
                    for i in range(1, len(truth))
                    if tuple(
                        arm[0] is not None and arm[i] is not None
                        for arm in poses.values()
                    )
                    == present
                ]
                counts[name] = len(indices)
                effects[name] = 0.0
                if indices:
                    ids = [0] + indices
                    estimates = [
                        score([arm[i] for i in ids], [truth[i] for i in ids], vertices)
                        for arm in poses.values()
                    ]
                    effects[name] = (
                        (estimates[0]["auc"] - estimates[1]["auc"])
                        * len(indices)
                        / (len(truth) - 1)
                    )
                if geometry:
                    geometry_by_group[name] = {}
                    for backend, arm in poses.items():
                        if arm[0] is None:
                            continue
                        object_in_initial_gauge = np.linalg.solve(arm[0], truth[0])
                        measurements = [pose_geometry(arm[i] @ object_in_initial_gauge, truth[i], center, axis)
                                        for i in indices if arm[i] is not None]
                        geometry_by_group[name][backend] = summarize_geometry(measurements)
            np.testing.assert_allclose(
                sum(effects.values()),
                row["sdk-cuda"]["auc"] - row["bundletrack"]["auc"],
                atol=1e-10,
            )
            components.append(
                dict(
                    subject=subject,
                    session=action,
                    camera=camera,
                    target=target,
                    grasp_target=row["grasp_target"],
                    frames=counts,
                    auc_difference=effects,
                    **(dict(geometry=geometry_by_group,
                            longest_to_second_mesh_variance=float(eigenvalues[-1] / eigenvalues[-2]))
                       if geometry else {}),
                )
            )
    summaries = {}
    for name, rows in (
        ("all", components),
        ("grasped", [r for r in components if r["grasp_target"]]),
    ):
        if not rows:
            continue
        recordings = {(r["subject"], r["session"]) for r in rows}
        paired = {
            group: mean(
                mean(
                    r["auc_difference"][group]
                    for r in rows
                    if (r["subject"], r["session"]) == recording
                )
                for recording in sorted(recordings)
            )
            for group in rows[0]["frames"]
        }
        np.testing.assert_allclose(
            sum(paired.values()),
            expected[name]["paired"]["recording_mean_paired_auc_gain"],
            atol=1e-10,
        )
        summaries[name] = dict(
            frames={group: sum(r["frames"][group] for r in rows) for group in paired},
            recording_weighted_auc_difference=paired,
        )
        if geometry:
            counts = {}
            for backend in ("sdk-cuda", "bundletrack"):
                sampled = [g[backend] for r in rows for g in r["geometry"].values() if g.get(backend)]
                published = sum(part["count"] for part in sampled)
                over100 = sum(part["centroid_over100mm"] for part in sampled)
                counts[backend] = dict(published=published, centroid_over100mm=over100,
                                       over100mm_per_published=over100 / published if published else None)
            summaries[name]["pooled_centroid_errors"] = counts
    return dict(summaries=summaries, tracks=components)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--geometry", action="store_true",
                        help="measure centroid, rotation and longest-axis errors within each availability group")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(analyze(args.data, args.receipt, args.geometry), indent=2, allow_nan=False) + "\n"
    )
