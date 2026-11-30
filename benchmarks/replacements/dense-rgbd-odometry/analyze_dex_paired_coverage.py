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


def analyze(data, receipt):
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
            counts, effects = {}, {}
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
    return dict(summaries=summaries, tracks=components)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(analyze(args.data, args.receipt), indent=2, allow_nan=False) + "\n"
    )
