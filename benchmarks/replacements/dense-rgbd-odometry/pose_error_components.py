"""Split paired vertex mean-square error into centroid motion and orientation about the centroid."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from qualify import (
    default_paths,
    load_obj_vertices,
    load_ycb_gt_poses,
    load_ycb_sequence_stems,
    polar_so3,
    YCB_SPEC_BY_ID,
)
from suite_common import load_laval_reference, sample_mesh_surface_points
from summarize_cloud_suite import verify_recording

ROOT = Path(__file__).parent / "receipts"


def read_rows(rows):
    return [
        polar_so3(row["pose"]) if row["status"] == "candidate" else None for row in rows
    ]


def split_errors(vertices, truth, tracks):
    center = vertices.mean(axis=0)
    centered = vertices - center
    covariance = centered.T @ centered / len(vertices)
    indices = [
        i
        for i in range(1, len(truth))
        if all(track[i] is not None for track in tracks.values())
    ]
    if not indices or any(
        len(track) != len(truth) or track[0] is None for track in tracks.values()
    ):
        raise ValueError("paired poses and frame-zero anchors required")
    result = {}
    for key, track in tracks.items():
        gauge = np.linalg.inv(track[0]) @ truth[0]
        errors = np.stack([track[i] @ gauge - truth[i] for i in indices])
        rotation = errors[:, :3, :3]
        displacement = rotation @ center + errors[:, :3, 3]
        centroid_sq = np.sum(displacement**2, axis=1)
        orientation_sq = np.einsum("nij,jk,nik->n", rotation, covariance, rotation)
        # Check the identity against direct corresponding-vertex errors at uniform intervals.
        for i in np.linspace(0, len(indices) - 1, min(5, len(indices)), dtype=int):
            direct = vertices @ rotation[i].T + errors[i, :3, 3]
            np.testing.assert_allclose(
                np.sum(direct**2, axis=1).mean(),
                centroid_sq[i] + orientation_sq[i],
                rtol=1e-10,
                atol=1e-16,
            )
        c, r = centroid_sq.mean() * 1e6, orientation_sq.mean() * 1e6
        result[key] = dict(
            centroid_mse_mm2=float(c),
            orientation_mse_mm2=float(r),
            vertex_rmse_mm=float(np.sqrt(c + r)),
        )
    return dict(
        denominator=len(truth) - 1,
        paired_frames=len(indices),
        arms=result,
        sdk_minus_native_mse_mm2={
            key: result["sdk"][key] - result["native"][key]
            for key in ("centroid_mse_mm2", "orientation_mse_mm2")
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--mask", choices=("reference", "generated"), default="reference")
    args = p.parse_args()
    paths = default_paths()
    scores = {}
    cloud = ROOT / "colab-ycb-suite" / args.mask
    for scene in sorted(YCB_SPEC_BY_ID):
        records, _, boot = verify_recording(cloud, scene, args.mask)
        seq = paths["ycb_root"] / scene
        truth = load_ycb_gt_poses(seq, load_ycb_sequence_stems(seq))
        model = paths["ycb_root"] / "models" / YCB_SPEC_BY_ID[scene].mesh_relpath
        assert (
            hashlib.sha256(model.read_bytes()).hexdigest()
            == records["edge-cuda"]["model_digest"]
        )
        tracks = {}
        for key, arm in (("sdk", "edge-cuda"), ("native", "bundletrack")):
            tracks[key] = read_rows(
                json.loads(
                    gzip.decompress(
                        (cloud / scene / (arm + "-poses.json.gz")).read_bytes()
                    )
                )
            )
        scores["ycb/" + scene] = dict(
            **split_errors(load_obj_vertices(model), truth, tracks), boot=boot
        )
    for scene in ("clock-hard", "clock-full", "cookiejar"):
        folder = ROOT / "sdk-cuda-edges/laval" / scene
        registered = json.loads((folder / "score.json").read_bytes())
        sdk = json.loads(gzip.decompress((folder / "poses.json.gz").read_bytes()))
        native = (
            paths["run_cache"] / "composed-native/laval-sam2" / scene / "results.json"
        )
        assert (
            hashlib.sha256(native.read_bytes()).hexdigest()
            == registered["baseline_sha256"]
        )
        truth, mesh = load_laval_reference(paths["laval_root"] / scene, len(sdk))
        assert (
            hashlib.sha256(mesh.read_bytes()).hexdigest() == registered["model_sha256"]
        )
        tracks = dict(
            sdk=[polar_so3(t) for t in sdk],
            native=read_rows(json.loads(native.read_bytes())),
        )
        scores["laval/" + scene] = split_errors(
            sample_mesh_surface_points(mesh, num_samples=100_000, seed=17),
            truth,
            tracks,
        )
    args.output.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
