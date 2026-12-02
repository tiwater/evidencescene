"""Decompose the available Laval trajectories and compare motion at four fixed lags."""

import gzip
import json
from pathlib import Path

import numpy as np
from audit_laval_rotation_intervals import angle_errors
from composed_laval import OUT, HERE, SCENES, sha
from pose_error_components import split_errors, read_rows
from suite_common import (
    default_paths,
    load_laval_reference,
    sample_mesh_surface_points,
    polar_so3,
)


def run():
    result = {}
    scored = json.loads((OUT / "scores.json").read_bytes())
    for scene in SCENES:
        row = scored[scene]
        refs, mesh = load_laval_reference(
            default_paths()["laval_root"] / scene,
            row["runs"]["combined"]["denominator"] + 1,
        )
        if sha(mesh) != row["model_sha256"]:
            raise ValueError("wrong mesh")
        sample = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
        center = np.r_[sample.mean(axis=0), 1.0]
        tracks = {}
        for arm, report in row["runs"].items():
            if "failure" in report:
                continue
            f = OUT / scene / (arm + ".json.gz")
            assert sha(f) == report["sha256"]
            tracks[arm] = [
                polar_so3(v)
                for v in json.loads(gzip.decompress(f.read_bytes()))["poses"]
            ]
        old = (
            HERE.parents[4]
            / "receipts/colab-laval-paired"
            / scene
            / "bundletrack-poses.json.gz"
        )
        tracks["archived-native"] = read_rows(
            json.loads(gzip.decompress(old.read_bytes()))
        )
        result[scene] = {}
        for arm in tracks.keys() - {"combined"}:
            two = {"sdk": tracks["combined"], "native": tracks[arm]}
            comp = split_errors(sample, refs, two)
            present = np.all([[p is not None for p in v] for v in two.values()], axis=0)
            truth = np.array(refs)
            rotations = {
                k: np.array(
                    [
                        v[:3, :3] if v is not None else np.full((3, 3), np.nan)
                        for v in traj
                    ]
                )
                for k, traj in two.items()
            }
            comp["local_motion"] = {}
            for lag in (1, 5, 20, 50):
                starts = np.flatnonzero(present[:-lag] & present[lag:])
                ends = starts + lag
                detail = {}
                for k, traj in two.items():
                    a = np.array([traj[i] for i in starts])
                    b = np.array([traj[i] for i in ends])
                    predicted = b @ np.linalg.inv(a) @ truth[starts] @ center
                    target = truth[ends] @ center
                    mm = np.linalg.norm(predicted[:, :3] - target[:, :3], axis=1) * 1000
                    degrees = angle_errors(rotations[k], truth[:, :3, :3], starts, ends)
                    detail[k] = dict(
                        center_error_p50_p95_mm=np.percentile(mm, [50, 95]).tolist(),
                        rotation_error_p50_p95_deg=np.percentile(
                            degrees, [50, 95]
                        ).tolist(),
                    )
                comp["local_motion"][lag] = dict(pairs=len(starts), **detail)
            result[scene][arm] = comp
    (OUT / "motion-components.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
