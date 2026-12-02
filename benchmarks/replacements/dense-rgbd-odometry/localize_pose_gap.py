"""Localize archived and SDK error differences in the two largest deficit sequences."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from qualify import default_paths, load_ycb_gt_poses, load_ycb_sequence_stems, polar_so3


def aligned_errors(poses, truth):
    if len(poses) != len(truth) or poses[0] is None:
        raise ValueError("incomplete trajectory or missing initial pose")
    gauge = np.linalg.inv(poses[0]) @ truth[0]
    errors = []
    for pose, reference in zip(poses[1:], truth[1:], strict=True):
        if pose is None:
            errors.append((np.nan,) * 5)
            continue
        relative = np.linalg.inv(reference) @ pose @ gauge
        angle = np.arccos(np.clip((np.trace(relative[:3, :3]) - 1) / 2, -1, 1))
        components = np.rad2deg(Rotation.from_matrix(relative[:3, :3]).as_rotvec())
        errors.append(
            (
                np.rad2deg(angle),
                np.linalg.norm(relative[:3, 3]) * 1000,
                *np.abs(components),
            )
        )
    return np.asarray(errors)


def relative_rotation_windows(trajectories, truth, width):
    """Measure relative rotation over disjoint windows in each camera gauge."""
    windows = []
    for start in range(0, len(truth) - 1, width):
        end = min(start + width, len(truth) - 1)
        reference = truth[end][:3, :3] @ truth[start][:3, :3].T
        entry = {"first": start, "last": end}
        for arm, poses in trajectories.items():
            if poses[start] is None or poses[end] is None:
                entry[arm] = None
                continue
            initial = np.asarray(poses[start])[:3, :3]
            final = np.asarray(poses[end])[:3, :3]
            delta = (final @ initial.T) @ reference.T
            entry[arm] = float(np.rad2deg(Rotation.from_matrix(delta).magnitude()))
        windows.append(entry)
    return windows


def main():
    from suite_common import open_laval_frames_and_gt

    root = Path(__file__).resolve().parent / "receipts"
    paths = default_paths()
    output = {}
    for group, seq in (
        ("laval", "clock-hard"),
        ("generated", "tomato_soup_can_yalehand0"),
    ):
        sdk = root / "sdk-cuda-edges" / group / seq
        raw = (sdk / "poses.json.gz").read_bytes()
        manifest = json.loads((sdk / "score.json").read_text())
        if group == "laval":
            _, _, truth, _ = open_laval_frames_and_gt(paths["laval_root"] / seq)
            comparison = "laval-sam2"
        else:
            directory = paths["ycb_root"] / seq
            truth = load_ycb_gt_poses(directory, load_ycb_sequence_stems(directory))
            comparison = "ycb-generated"
        native_path = (
            paths["run_cache"] / "composed-native" / comparison / seq / "results.json"
        )
        native = native_path.read_bytes()
        if hashlib.sha256(native).hexdigest() != manifest["baseline_sha256"]:
            raise ValueError("native trajectory checksum mismatch")
        records = json.loads(native)
        if [r["index"] for r in records] != list(range(len(truth))):
            raise ValueError("native frame identity mismatch")
        bt = [
            polar_so3(r["pose"]) if r["status"] == "candidate" else None
            for r in records
        ]
        trajectories = dict(sdk=json.loads(gzip.decompress(raw)), bundletrack=bt)
        arms = {name: aligned_errors(poses, truth) for name, poses in trajectories.items()}
        segments = []
        for indices in np.array_split(np.arange(len(truth) - 1), 6):
            row = dict(first_frame=int(indices[0]) + 1, last_frame=int(indices[-1]) + 1)
            for arm, errors in arms.items():
                values = errors[indices]
                angle, translation, *components = np.nanmean(values, axis=0)
                row[arm] = dict(
                    mean_rotation_deg=angle,
                    mean_object_origin_mm=translation,
                    mean_absolute_object_rotation_vector_xyz_deg=components,
                    missing=int(np.isnan(values[:, 0]).sum()),
                )
            segments.append(row)
        output[seq] = dict(
            sdk_poses_gzip_sha256=hashlib.sha256(raw).hexdigest(),
            native_sha256=manifest["baseline_sha256"],
            segments=segments,
            relative_rotation_deg_16_frame_windows=relative_rotation_windows(trajectories, truth, 16),
        )
    (root / "pose-gap-segments.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
