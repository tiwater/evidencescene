"""Development scoring only: test whether fitted hand motion explains missed object poses."""

import argparse, gzip, hashlib, io, json, tarfile
from pathlib import Path
import numpy as np
import yaml
from zipfile import ZipFile
import cv2
from diagnose_support_orientation import plane
from scipy.spatial.transform import Rotation
from score_dex_pair import MODELS
from qualify import polar_so3
from analyze_dex_paired_coverage import pose_geometry


def rigid(a, b):
    x = a.mean(0)
    y = b.mean(0)
    u, _, vt = np.linalg.svd((a - x).T @ (b - y))
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rot = (vt.T * [1, 1, sign]) @ u.T
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = y - rot @ x
    return m


def evaluate(data, paired):
    rows = json.loads((paired / "rows.json").read_text())
    result = []
    with tarfile.open(paired / "paired-tracks.tar.gz") as pack:
        for row in rows:
            if not row["grasp_target"] or row["status"] != "scored":
                continue
            subj, act, cam = (row[k] for k in ("subject", "session", "camera"))
            obj = row["target"]
            blob = pack.extractfile(
                f"results/candidate/{subj}--{act}--{cam}/{obj}.json.gz"
            ).read()
            if hashlib.sha256(blob).hexdigest() != row["trajectory_sha256"]["sdk-cuda"]:
                raise ValueError(obj)
            poses = json.loads(gzip.decompress(blob))["poses"]
            last = None
            out = []
            temporal = None
            mesh = np.loadtxt(data / "models" / MODELS[obj - 1] / "points.xyz")
            center = np.r_[mesh.mean(0), 1.0]
            axis = np.linalg.eigh(np.cov(mesh.T))[1][:, -1]
            with (
                ZipFile(next((data / "inputs").glob(f"{act}-{cam}-*.zip"))) as z,
                tarfile.open(data / "data" / subj / (act + ".tar")) as tar,
            ):
                k = np.array(json.loads(z.read("camera.json"))["intrinsics"])

                def depth_plane(i, surround):
                    def dec(tag):
                        return cv2.imdecode(
                            np.frombuffer(z.read(f"{tag}/{i:06d}.png"), np.uint8), -1
                        )

                    m = np.uint8(dec("seg") == obj)
                    depth = dec("depth")
                    mask = (
                        (
                            (cv2.dilate(m, np.ones((27, 27), np.uint8)) > 0)
                            & (cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0)
                        )
                        if surround
                        else cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
                    )
                    return plane(mask, depth, k)

                slot = yaml.safe_load(tar.extractfile("meta.yml"))["ycb_ids"].index(obj)
                for i, pose in enumerate(poses):
                    with np.load(
                        io.BytesIO(tar.extractfile(f"{cam}/labels_{i:06d}.npz").read())
                    ) as f:
                        h = f["joint_3d"]
                        ref = f["pose_y"][slot]
                    if (
                        not ref.any()
                        or h.shape != (1, 21, 3)
                        or not np.all(h[0, :, 2] > 0)
                    ):
                        continue
                    ref = polar_so3(np.vstack([ref, [0, 0, 0, 1]]))
                    h = h[0].astype(float)
                    if pose is not None:
                        last = (i, ref, h)
                        temporal = None
                        continue
                    if last is None:
                        continue
                    j, origin, hand = last
                    transform = rigid(hand, h)
                    c, r, _ = pose_geometry(transform @ origin, ref, center, axis)
                    displacement = np.linalg.norm(
                        (hand @ transform[:3, :3].T + transform[:3, 3]) - h, axis=1
                    )
                    correction = {}
                    old = depth_plane(j, True)
                    now = depth_plane(i, False)
                    if old is not None and now is not None:
                        predicted = transform[:3, :3] @ old[0]
                        unsigned = now[0]
                        if temporal is None:
                            expected = predicted
                        else:
                            hand_then, normal_then = temporal
                            expected = rigid(hand_then, h)[:3, :3] @ normal_then
                        signed = unsigned if expected @ unsigned >= 0 else -unsigned
                        step = float(
                            np.rad2deg(np.arccos(np.clip(expected @ signed, -1, 1)))
                        )
                        temporal = h, signed
                        errors = []
                        for sign in (1.0, -1.0):
                            target = sign * unsigned
                            cross = np.cross(predicted, target)
                            angle = np.arctan2(
                                np.linalg.norm(cross), predicted @ target
                            )
                            rot = (
                                Rotation.from_rotvec(
                                    cross * (angle / max(np.linalg.norm(cross), 1e-12))
                                ).as_matrix()
                                @ transform[:3, :3]
                                @ origin[:3, :3]
                            )
                            residual = Rotation.from_matrix(
                                rot.T @ ref[:3, :3]
                            ).magnitude()
                            errors.append(
                                (float(np.rad2deg(angle)), float(np.rad2deg(residual)))
                            )
                        correction = dict(
                            closest_normal_rotation_error_deg=min(errors)[1],
                            best_sign_rotation_error_deg=min(v[1] for v in errors),
                            normal_disagreement_deg=min(errors)[0],
                            temporal_normal_step_deg=step,
                            temporal_rotation_error_deg=errors[
                                0 if expected @ unsigned >= 0 else 1
                            ][1],
                        )
                    out.append(
                        dict(
                            **correction,
                            frame=i,
                            anchor=j,
                            centroid_mm=float(c),
                            rotation_deg=float(r),
                            hand_rigid_residual_p80_mm=float(
                                np.percentile(displacement, 80) * 1000
                            ),
                        )
                    )
            result.append(
                dict(subject=subj, session=act, camera=cam, target=obj, scored_gaps=out)
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.data, a.paired), indent=2) + "\n")
