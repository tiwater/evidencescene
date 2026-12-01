"""Use only a prior SDK pose, public RGB-D and GPU hand observations for the rigid proposal."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from diagnose_support_orientation import plane
from planar_appearance import samples, align
from evidencescene.tracking._grasp_support import TIPS, measured_hand, target_points
from evidencescene.tracking._multiview_registration import rigid
from evidencescene.tracking._partial_grasp_material import partial_measured_hand


def localized_hand(frame, record):
    if record is None:
        return None
    uv = np.asarray(record["pixels"])
    world = np.asarray(record["world"])
    hand = measured_hand(frame, uv, world, use_surface_consensus=True)
    if hand is None:
        hand = partial_measured_hand(frame, uv, world)
    return hand


def fit_normal(frame, surround):
    mask = np.uint8(frame.mask)
    if surround:
        m = (cv2.dilate(mask, np.ones((27, 27), np.uint8)) > 0) & (
            cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0
        )
    else:
        m = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    return plane(m, frame.depth_mm, frame.intrinsics)


def infer(data, hands, paired, *, material=False):
    scores = json.loads((paired / "rows.json").read_text())
    lookup = {(r["subject"], r["session"], r["camera"], r["target"]): r for r in scores}
    result = []
    with tarfile.open(paired / "paired-tracks.tar.gz") as archive:
        for clip in json.loads((data / "plan.json").read_text()):
            key = [clip[k] for k in ("subject", "session", "camera")]
            source = data / "inputs" / clip["filename"]
            records = json.loads(
                gzip.decompress((hands / (source.stem + ".json.gz")).read_bytes())
            )
            if (
                records["source_sha256"]
                != hashlib.sha256(source.read_bytes()).hexdigest()
            ):
                raise ValueError(source)
            with ZipFile(source) as z:
                k = np.array(json.loads(z.read("camera.json"))["intrinsics"])
                for obj in clip["objects"]:
                    r = lookup.pop((*key, obj))
                    blob = archive.extractfile(
                        f"results/candidate/{'--'.join(key)}/{obj}.json.gz"
                    ).read()
                    if (
                        hashlib.sha256(blob).hexdigest()
                        != r["trajectory_sha256"]["sdk-cuda"]
                    ):
                        raise ValueError(obj)
                    poses = json.loads(gzip.decompress(blob))["poses"]
                    row = dict(
                        subject=key[0],
                        session=key[1],
                        camera=key[2],
                        target=obj,
                        gaps=[],
                    )
                    result.append(row)
                    if all(p is not None for p in poses):
                        continue
                    anchor = None
                    temporal = None
                    for i, prior in enumerate(poses):
                        gap = dict(frame=i, verified_anchors=[], proposal=None)
                        if prior is None:
                            row["gaps"].append(gap)

                        def read(tag):
                            return cv2.imdecode(
                                np.frombuffer(z.read(f"{tag}/{i:06d}.png"), np.uint8),
                                -1,
                            )

                        frame = SimpleNamespace(
                            mask=read("seg") == obj,
                            depth_mm=read("depth"),
                            intrinsics=k,
                            rgb=cv2.imdecode(
                                np.frombuffer(z.read(f"rgb/{i:06d}.jpg"), np.uint8),
                                cv2.IMREAD_COLOR,
                            ),
                        )
                        h = localized_hand(frame, records["hands"][i])
                        if h is None:
                            continue
                        side = records["hands"][i]["side"]
                        surface = target_points(frame)
                        if surface is None:
                            continue
                        tips = h[TIPS]
                        tips = tips[np.isfinite(tips).all(1)]
                        if len(tips) < 2:
                            continue
                        distances = np.linalg.norm(surface[:, None] - tips, axis=2).min(
                            1
                        )
                        near = distances < 0.075
                        if near.sum() < 6 or distances.min() > 0.045:
                            continue
                        if prior is not None:
                            surround = fit_normal(frame, True)
                            if surround is not None:
                                anchor = (
                                    i,
                                    h,
                                    side,
                                    np.asarray(prior),
                                    surround[0],
                                    surface[near],
                                    samples(
                                        frame,
                                        surround[0],
                                        np.median(surface[near], axis=0),
                                    ),
                                )
                                temporal = h, surround[0], i
                            continue
                        if anchor is None or anchor[2] != side or i - anchor[0] > 64:
                            continue
                        j, old, _, base, normal, contact, source_view = anchor
                        common = np.isfinite(old).all(1) & np.isfinite(h).all(1)
                        if common.sum() < 8:
                            continue
                        iso = rigid(old[common], h[common])
                        residual = np.linalg.norm(
                            old[common] @ iso[:3, :3].T + iso[:3, 3] - h[common], axis=1
                        )
                        if np.percentile(residual, 80) > 0.03:
                            continue
                        now = fit_normal(frame, False)
                        if now is None:
                            continue
                        prev_h, prev_normal, prev_i = temporal
                        joint = np.isfinite(h).all(1) & np.isfinite(prev_h).all(1)
                        if joint.sum() < 8:
                            continue
                        expected = rigid(prev_h[joint], h[joint])[:3, :3] @ prev_normal
                        signed = now[0] if now[0] @ expected >= 0 else -now[0]
                        temporal = h, signed, i
                        predicted = iso[:3, :3] @ normal
                        cross = np.cross(predicted, signed)
                        angle = np.arctan2(np.linalg.norm(cross), predicted @ signed)
                        turn = Rotation.from_rotvec(
                            cross * angle / max(1e-12, np.linalg.norm(cross))
                        ).as_matrix()
                        # Apply the correction about the observed grasp surface.
                        pivot = np.median(contact @ iso[:3, :3].T + iso[:3, 3], axis=0)
                        adjust = np.eye(4)
                        adjust[:3, :3] = turn
                        adjust[:3, 3] = pivot - turn @ pivot
                        motion = adjust @ iso
                        points = contact @ motion[:3, :3].T + motion[:3, 3]
                        f = cKDTree(surface[near]).query(points)[0]
                        rev = cKDTree(points).query(surface[near])[0]
                        if material:
                            visible = samples(frame, now[0], now[2])
                            if source_view is None or visible is None:
                                continue
                            aligned = align(source_view, visible, motion)
                            if aligned is None:
                                continue
                            motion, info = aligned
                            gap["verification"] = info
                            if not info["checked"]:
                                continue
                        gap.update(
                            verified_anchors=[j],
                            proposal=(motion @ base).tolist(),
                            hand_residual_p80_mm=float(
                                np.percentile(residual, 80) * 1000
                            ),
                            contact_forward_mm=float(np.median(f) * 1000),
                            contact_reverse_mm=float(np.median(rev) * 1000),
                            normal_step_deg=float(
                                np.rad2deg(np.arccos(np.clip(expected @ signed, -1, 1)))
                            ),
                            elapsed_since_normal=i - prev_i,
                            foreground_fraction=now[1],
                        )
    if lookup:
        raise ValueError("missing targets")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "hands", "paired", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--material", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    a.out.write_text(
        json.dumps(infer(a.data, a.hands, a.paired, material=a.material), indent=2)
        + "\n"
    )
