"""Inspect measured RGB-D support for a labeled rotation between consecutive frames."""

import argparse
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from cache_dex_s0 import digest
from score_dex_pair import MODELS, polar_so3


def read_view(sensor, reference, camera, slot, target, index):
    def image(name, extension):
        encoded = sensor.read(f"{name}/{index:06}.{extension}")
        return cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)

    with np.load(
        io.BytesIO(reference.extractfile(f"{camera}/labels_{index:06}.npz").read()),
        allow_pickle=False,
    ) as item:
        pose = item["pose_y"][slot]
    if not pose.any():
        raise ValueError("both frames need an annotated pose")
    return (
        image("seg", "png") == target,
        image("rgb", "jpg"),
        image("depth", "png"),
        polar_so3(np.vstack((pose, [0, 0, 0, 1]))),
    )


def overlap(first, second, motion, intrinsics):
    mask, color, depth, _ = first
    target, image, ranges, _ = second
    y, x = np.nonzero(mask & (depth > 0))
    z = depth[y, x] * 0.001
    xyz = np.column_stack(
        (
            (x - intrinsics[0, 2]) * z / intrinsics[0, 0],
            (y - intrinsics[1, 2]) * z / intrinsics[1, 1],
            z,
        )
    )
    moved = xyz @ motion[:3, :3].T + motion[:3, 3]
    visible = moved[:, 2] > 0
    uv = np.rint(
        moved[:, :2] / np.maximum(moved[:, 2:], 1e-8) * intrinsics.diagonal()[:2]
        + intrinsics[:2, 2]
    ).astype(int)
    u, v = uv.T
    visible &= (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
    x, y, u, v, moved = x[visible], y[visible], u[visible], v[visible], moved[visible]
    joint = (
        target[v, u]
        & (ranges[v, u] > 0)
        & (np.abs(ranges[v, u] * 0.001 - moved[:, 2]) < 0.008)
    )
    difference = np.max(np.abs(color[y, x].astype(float) - image[v, u]), axis=1)
    return dict(
        source_rays=len(z),
        joint_surface_rays=int(joint.sum()),
        joint_surface_cells=len(
            np.unique(np.column_stack((x[joint] // 4, y[joint] // 4)), axis=0)
        ),
        joint_color_rays=int((joint & (difference < 20)).sum()),
        median_color_difference=float(np.median(difference[joint]))
        if joint.any()
        else None,
    )


def inspect(data, subject, session, camera, target, frame):
    plan = json.loads((data / "plan.json").read_text())
    (clip,) = [
        item
        for item in plan
        if (item["subject"], item["session"], item["camera"])
        == (subject, session, camera)
    ]
    if target not in clip["objects"] or not 0 < frame < clip["frames"]:
        raise ValueError(
            "target or consecutive frame pair is outside the registered input"
        )
    path = data / "inputs" / clip["filename"]
    if not path.stem.endswith("-" + digest(path)):
        raise ValueError("registered sensor archive digest mismatch")
    mesh = np.loadtxt(data / "models" / MODELS[target - 1] / "points.xyz")
    center = mesh.mean(axis=0)
    axis = np.linalg.eigh(np.cov(mesh.T))[1][:, -1]
    with (
        ZipFile(path) as packets,
        tarfile.open(data / "data" / subject / (session + ".tar")) as ground_truth,
    ):
        slot = yaml.safe_load(ground_truth.extractfile("meta.yml"))["ycb_ids"].index(
            target
        )
        k = np.array(json.loads(packets.read("camera.json"))["intrinsics"])
        first, second = [
            read_view(packets, ground_truth, camera, slot, target, index)
            for index in (frame - 1, frame)
        ]
    old, new = first[-1], second[-1]
    old_axis, new_axis = old[:3, :3] @ axis, new[:3, :3] @ axis
    old_center, new_center = (
        old[:3, :3] @ center + old[:3, 3],
        new[:3, :3] @ center + new[:3, 3],
    )
    cross = np.cross(old_axis, new_axis)
    sine, cosine = np.linalg.norm(cross), old_axis @ new_axis
    if sine < 1e-10 and cosine < 0:
        raise ValueError(
            "the minimum rotation axis is ambiguous for antipodal directions"
        )
    tilt = np.arctan2(sine, cosine)
    rotation = Rotation.from_rotvec(cross / max(sine, 1e-12) * tilt).as_matrix()
    no_roll = np.eye(4)
    no_roll[:3, :3], no_roll[:3, 3] = rotation, new_center - rotation @ old_center
    delta = Rotation.from_matrix(old[:3, :3].T @ new[:3, :3]).as_rotvec()
    angle = np.linalg.norm(delta)
    result = dict(
        rotation_deg=float(np.rad2deg(angle)),
        angle_to_long_axis_deg=float(
            np.rad2deg(np.arccos(np.clip(abs(delta @ axis) / angle, 0, 1)))
        )
        if angle > 1e-10
        else None,
        axis_tilt_deg=float(np.rad2deg(tilt)),
        centroid_displacement_mm=float(1000 * np.linalg.norm(new_center - old_center)),
    )
    for label, p in (
        ("annotated", new @ np.linalg.inv(old)),
        ("axis_tilt_and_centroid_without_roll", no_roll),
    ):
        result[label] = dict(
            forward=overlap(first, second, p, k),
            reverse=overlap(second, first, np.linalg.inv(p), k),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    for name in ("subject", "session", "camera"):
        parser.add_argument(name)
    for name in ("target", "frame"):
        parser.add_argument(name, type=int)
    print(json.dumps(inspect(**vars(parser.parse_args())), indent=2, allow_nan=False))
