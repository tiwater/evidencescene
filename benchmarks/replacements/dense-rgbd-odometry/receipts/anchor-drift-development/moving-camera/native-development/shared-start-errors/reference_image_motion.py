"""Compare annotated early motion to held-out background image features on open sequences."""

import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from first_view_descriptors import errors, rotation_distance, apply
from live_gauge_handoff import OUT
from live_initialization import BENCH, DEV_SOURCES
from scene_first_gauge import solver
from score_ycbm_common_start import read_references


def packet(folder, i, k):
    stem = f"{i:06d}"

    def im(suffix):
        with Image.open(folder / (stem + suffix)) as f:
            return np.asarray(f.convert("RGB") if suffix == ".jpg" else f).copy()

    mask = im(".seg.png")
    return SimpleNamespace(
        color_rgb=im(".jpg"),
        depth_mm=np.rint(im(".depth.png").astype(float) / 10).astype(np.uint16),
        mask=mask != 0,
        intrinsics=k,
        evidence_hash=str(i),
    ), set(np.unique(mask).tolist())


def reprojection_audit(first, current, pose, k):
    # The official cuboid is in centimeters. Project its corresponding corners
    # with the evaluator's transform and directly compare with the original file.
    points = np.asarray(current["cuboid"]) * 0.01
    uv = np.array(first["projected_cuboid"])
    err = errors(pose, points, uv, k)
    q0 = Rotation.from_quat(first["quaternion_xyzw"]).as_matrix()
    qi = Rotation.from_quat(current["quaternion_xyzw"]).as_matrix()
    rot = q0 @ qi.T
    tr = (np.asarray(first["location"]) - rot @ np.asarray(current["location"])) * 0.01
    expected = np.eye(4)
    expected[:3, :3] = rot
    expected[:3, 3] = tr
    return dict(
        max_cuboid_projection_px=float(np.max(err)),
        quaternion_motion_max_abs=float(np.max(abs(expected - pose))),
    )


def epipolar(p, first, now, k):
    t = p[:3, 3]
    if np.linalg.norm(t) < 1e-8:
        return None
    tx = np.cross(t, np.eye(3)).T
    ki = np.linalg.inv(k)
    f = ki.T @ tx @ p[:3, :3] @ ki
    a = np.column_stack((first, np.ones(len(first))))
    b = np.column_stack((now, np.ones(len(now))))
    fa = b @ f.T
    fb = a @ f
    v = np.abs(np.sum(a * fa, axis=1)) / np.sqrt(
        np.maximum(1.0e-30, np.sum(fa[:, :2] ** 2 + fb[:, :2] ** 2, axis=1))
    )
    return float(np.median(v))


def run(cache, repo):
    model = solver(repo)
    lib = sys.modules[model.__module__]
    cv2.setNumThreads(1)
    split = json.loads((repo / BENCH / "receipts/ycbm-scene-split.json").read_bytes())
    groups = split["partitions"]
    scenes = groups["development"] + groups["opened"] + groups["validation"]
    if len(set(scenes)) != 22 or set(scenes) & set(groups["reserved_test"]):
        raise ValueError("unregistered scene")
    rows = []
    for s in scenes:
        if s in groups["development"]:
            (data,) = [
                cache / k / "data"
                for k in DEV_SOURCES
                if (cache / k / "data/inputs" / s).is_dir()
            ]
        else:
            data = cache / "ag-r200-init/ycbm-data"
        folder = data / "inputs" / s
        refs = read_references(data / "truth" / s, split["frame_counts"][s])
        objects = json.loads((folder / "_object_settings.json").read_bytes())[
            "exported_objects"
        ]
        cam = json.loads((folder / "_camera_settings.json").read_bytes())[
            "camera_settings"
        ][0]["intrinsic_settings"]
        k = np.array(
            [
                [cam["fx"], cam.get("s", 0), cam["cx"]],
                [0, cam["fy"], cam["cy"]],
                [0, 0, 1],
            ]
        )
        for a, b in ((0, 5), (5, 10), (50, 55)):
            labels = [
                {
                    o["class"]: o
                    for o in json.loads(
                        (data / "truth" / s / f"{t:06d}.json").read_bytes()
                    )["objects"]
                }
                for t in (a, b)
            ]
            first, va = packet(folder, a, k)
            current, vb = packet(folder, b, k)
            row = dict(scene=s, pair=[a, b])
            rows.append(row)
            rigid = model(first)
            bg = lib.extract_background_sift(current)
            cv2.setRNGSeed(0)
            fit = rigid.estimate_background(current, current_bg=bg)
            if fit is None:
                row["status"] = "no_verified_camera_fit"
                continue
            row["status"] = "verified_camera_fit"
            now_i, orig_i = lib.cpu_sift_pairs(bg[3], rigid.descriptors)
            uv = rigid.points[orig_i]
            now = bg[2][now_i]
            x, y = np.rint(now).astype(int).T
            z = current.depth_mm[y, x] * 0.001
            cells = np.floor(uv / 32).astype(int)
            eligible = (
                (z >= 0.08) & (z <= 6) & ((cells[:, 0] + 2 * cells[:, 1]) % 4 == 0)
            )
            now, uv, z = now[eligible], uv[eligible], z[eligible]
            xyz = lib.lift(now, z, k)
            point = np.median(xyz, axis=0)

            def residual(p):
                e = errors(p, xyz, uv, k)
                return dict(
                    median_px=float(np.median(np.minimum(e, 1e4))),
                    median_sampson_px=epipolar(p, uv, now, k),
                    within_2p2=float(np.mean(e < 2.2)),
                )

            bg_pose = fit[0]
            row.update(held_points=len(z), background=residual(bg_pose))
            perobj = {}
            motions = []
            for obj in objects:
                oid = obj["segmentation_class_id"]
                name = obj["class"]
                if oid not in va & vb or name not in refs:
                    continue
                pa, pb = refs[name][a], refs[name][b]
                if pa is None or pb is None:
                    continue
                p = pa @ np.linalg.inv(pb)
                motions.append(p)
                perobj[name] = dict(
                    **residual(p),
                    **reprojection_audit(labels[0][name], labels[1][name], p, k),
                    rotation_difference_deg=rotation_distance(p, bg_pose),
                    difference_at_background_mm=float(
                        1000 * np.linalg.norm(apply(p, point) - apply(bg_pose, point))
                    ),
                )
            row["objects"] = perobj
            diffs = [
                (
                    rotation_distance(p, q),
                    float(1000 * np.linalg.norm(apply(p, point) - apply(q, point))),
                )
                for p, q in itertools.combinations(motions, 2)
            ]
            row["reference_pairwise_max_deg_mm"] = (
                np.max(diffs, axis=0).tolist() if diffs else None
            )
    results = {}
    for pair in ([0, 5], [5, 10], [50, 55]):
        test = [
            r
            for r in rows
            if r["pair"] == pair
            and r["status"] == "verified_camera_fit"
            and r["objects"]
        ]
        agree = [
            r
            for r in test
            if len(r["objects"]) >= 3
            and r["reference_pairwise_max_deg_mm"][0] <= 3
            and r["reference_pairwise_max_deg_mm"][1] <= 8
        ]

        def stats(g):
            if not g:
                return None
            rgb = [r["background"]["median_px"] for r in g]
            ref = [
                np.median([v["median_px"] for v in r["objects"].values()]) for r in g
            ]
            return dict(
                scenes=len(g),
                median_scene_held_px=dict(
                    rgbd=float(np.median(rgb)), reference=float(np.median(ref))
                ),
                reference_over_3px=sum(float(v) > 3 for v in ref),
                rgbd_over_3px=sum(v > 3 for v in rgb),
            )

        results[str(pair)] = dict(
            all=stats(test), three_or_more_agreeing_objects=stats(agree)
        )
    (OUT / "reference-image-motion.json").write_text(
        json.dumps(dict(summary=results, rows=rows), indent=2, allow_nan=False) + "\n"
    )
    print(results)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
