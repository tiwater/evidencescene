"""Measure whether a local support normal transfers to a later measured foreground plane."""

import argparse
import io
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from diagnose_support_orientation import plane, silhouette_frame
from angular_material import descriptor, propose


def evaluate(data):
    records = []
    for clip in json.loads((data / "plan.json").read_bytes()):
        camera = clip["camera"]
        session = clip["session"]
        with (
            ZipFile(data / "inputs" / clip["filename"]) as z,
            tarfile.open(data / "data" / clip["subject"] / (session + ".tar")) as t,
        ):

            def image(k, i):
                return cv2.imdecode(
                    np.frombuffer(z.read(f"{k}/{i:06d}.png"), np.uint8), -1
                )

            k = np.array(json.loads(z.read("camera.json"))["intrinsics"])
            meta = yaml.safe_load(t.extractfile("meta.yml"))
            anchors = {}
            rows = {}
            for i in range(0, clip["frames"], 4):
                seg, depth = image("seg", i), image("depth", i)
                rgb = cv2.imdecode(
                    np.frombuffer(z.read(f"rgb/{i:06d}.jpg"), np.uint8),
                    cv2.IMREAD_COLOR,
                )
                with np.load(
                    io.BytesIO(t.extractfile(f"{camera}/labels_{i:06d}.npz").read())
                ) as f:
                    refs = f["pose_y"]
                for target in clip["objects"]:
                    m = np.uint8(seg == target)
                    if i == 0:
                        row = dict(
                            session=session,
                            camera=camera,
                            target=target,
                            observations=[],
                        )
                        rows[target] = row
                        records.append(row)
                        ring = (cv2.dilate(m, np.ones((27, 27), np.uint8)) > 0) & (
                            cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0
                        )
                        source = plane(ring, depth, k)
                        ref = refs[meta["ycb_ids"].index(target)]
                        if source is not None and ref.any():
                            anchors[target] = (
                                source[0],
                                Rotation.from_matrix(ref[:, :3]).as_matrix(),
                                silhouette_frame(m, k, source),
                                descriptor(m, rgb, k, source),
                            )
                        continue
                    if target not in anchors:
                        continue
                    current = plane(
                        cv2.erode(m, np.ones((3, 3), np.uint8)) > 0, depth, k
                    )
                    ref = refs[meta["ycb_ids"].index(target)]
                    if current is None or not ref.any():
                        continue
                    first, rotation, prior, material = anchors[target]
                    true_motion = (
                        Rotation.from_matrix(ref[:, :3]).as_matrix() @ rotation.T
                    )
                    expected = true_motion @ first
                    angle = np.degrees(
                        np.arccos(np.clip(abs(current[0] @ expected), 0, 1))
                    )
                    obs = dict(
                        index=i,
                        normal_discrepancy_deg=float(angle),
                        foreground_plane_fraction=current[1],
                    )
                    basis = silhouette_frame(m, k, current)
                    if prior is not None and basis is not None:
                        obs["source_axis_ratio"] = prior[1]
                        obs["current_axis_ratio"] = basis[1]
                        errors = []
                        for u, v in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                            motion = (basis[0] * np.array([u, v, u * v])) @ prior[0].T
                            errors.append(
                                float(
                                    np.rad2deg(
                                        Rotation.from_matrix(
                                            motion.T @ true_motion
                                        ).magnitude()
                                    )
                                )
                            )
                        obs["orientation_discrepancies_deg"] = errors
                    current_material = descriptor(m, rgb, k, current)
                    if material is not None and current_material is not None:
                        predicted, margin = propose(material, current_material)
                        obs["material_rotation_error_deg"] = float(
                            np.rad2deg(
                                Rotation.from_matrix(
                                    predicted.T @ true_motion
                                ).magnitude()
                            )
                        )
                        obs["material_margin"] = margin
                    rows[target]["observations"].append(obs)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(evaluate(a.data), indent=2) + "\n")
