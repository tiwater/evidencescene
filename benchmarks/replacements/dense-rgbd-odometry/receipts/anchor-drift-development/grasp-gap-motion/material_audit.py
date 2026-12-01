"""Evaluate public foreground correspondences against annotated moving surfaces on opened recordings."""

import argparse
import gzip
import io
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from measure import HERE, COHORTS, MODELS, polar_so3, sha, track
from prepare import check_render, decode_grid, render, triangles
from ray_motion import correspondences


def project(points, k):
    p = points @ k.T
    return p[:, :2] / p[:, 2:]


def stats(values):
    return {
        "n": len(values),
        "median": float(np.median(values)) if len(values) else None,
        "p90": float(np.quantile(values, 0.9)) if len(values) else None,
    }


def sample(image, uv):
    x, y = np.rint(uv).astype(int).T
    return image[y, x]


def compare(a, b, old, new, sdk_motion, k):
    source_z, old_edge, old_pose = old
    current_z, new_edge, new_pose = new
    out = {"matched": len(a)}
    if not len(a):
        return out
    za = sample(source_z, a[:, :2])
    zb = sample(current_z, b[:, :2])
    good = np.isfinite(za) & np.isfinite(zb)
    a, b, za, zb = a[good], b[good], za[good], zb[good]
    out["on_both_mesh_surfaces"] = len(a)
    if not len(a):
        return out
    interior = np.minimum(sample(old_edge, a[:, :2]), sample(new_edge, b[:, :2]))
    rays = np.column_stack((a[:, :2], np.ones(len(a)))) @ np.linalg.inv(k).T
    x = rays * za[:, None]
    motion = new_pose @ np.linalg.inv(old_pose)
    material = x @ motion[:3, :3].T + motion[:3, 3]
    estimated = x @ sdk_motion[:3, :3].T + sdk_motion[:3, 3]
    valid = (material[:, 2] > 0.05) & (estimated[:, 2] > 0.05)
    ua = project(material[valid], k)
    us = project(estimated[valid], k)
    # Check if the originally visible material is still visible at its projected destination.
    h, w = current_z.shape
    ix, iy = np.rint(ua).astype(int).T
    field = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    front = np.full(len(ua), np.inf)
    front[field] = current_z[iy[field], ix[field]]
    target = np.zeros(len(ua), dtype=bool)
    target[field] = new_edge[iy[field], ix[field]] > 0
    visible = target & (interior[valid] > 0) & np.isfinite(front) & (abs(front - material[valid, 2]) < 0.010)
    xy = b[valid, :2]
    flow_err = np.linalg.norm(ua - xy, axis=1)
    sdk_err = np.linalg.norm(us - xy, axis=1)
    range_a = a[valid, 2]
    range_b = b[valid, 2]
    for label, keep in (
        ("visible", visible),
        ("interior", visible & (interior[valid] >= 5.0)),
    ):
        measured = keep & (range_a > 0) & (range_b > 0)
        out[label] = {
            "reference_flow_px": stats(flow_err[keep]),
            "sdk_flow_px": stats(sdk_err[keep]),
            "reference_within_3px": int((keep & (flow_err < 3.0)).sum()),
            "source_abs_range_mm": stats(
                abs(range_a[measured] - 1000 * za[valid][measured])
            ),
            "destination_abs_range_mm": stats(
                abs(range_b[measured] - 1000 * zb[valid][measured])
            ),
            "hypotheses_apart_px": stats(np.linalg.norm(ua[keep] - us[keep], axis=1)),
        }
    return out


def run(cache, models):
    check_render()
    cv2.setNumThreads(1)
    scores = json.loads(
        gzip.decompress((HERE / "fixed-rotation-scores.json.gz").read_bytes())
    )
    scored = {
        (r["subject"], r["recording"], r["camera"], r["target"]): r for r in scores
    }
    results = []
    for suffix, folder in COHORTS.items():
        data = cache / folder
        receipt = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        native_dir = (
            receipt.parent
            / json.loads((receipt / "archived-native-accuracy.json").read_bytes())[
                "native_receipt"
            ]
        )
        native = {
            (r["subject"], r["session"], r["camera"], r["target"]): r
            for r in json.loads((native_dir / "rows.json").read_bytes())
        }
        packets = {
            (p["session"], p["camera"]): p
            for p in json.loads((data / "plan.json").read_bytes())
        }
        with tarfile.open(receipt / "candidate-tracks.tar.gz") as tf:
            for row in json.loads((receipt / "summary.json").read_bytes())["rows"]:
                if not row["grasped"]:
                    continue
                sub, rec, cam, obj = key = tuple(
                    row[k] for k in ("subject", "session", "camera", "target")
                )
                if sub not in ("20200709-subject-01", "20200813-subject-02"):
                    raise ValueError("opened development only")
                baseline = scored.pop(key)
                original = native[key]
                raw = track(
                    tf, f"{sub}/{rec}/{cam}/{obj}.json.gz", baseline["sdk_sha256"]
                )
                source = data / "inputs" / packets[rec, cam]["filename"]
                shard = data / "data" / sub / (rec + ".tar")
                matches = (
                    cache
                    / "consensus-bearing-dev/observations"
                    / (source.stem + ".json.gz")
                )
                annotations = json.loads(gzip.decompress(matches.read_bytes()))
                if (
                    sha(shard) != original["action_sha256"]
                    or sha(source) != raw["archive_sha256"]
                    or annotations["source_sha256"] != raw["archive_sha256"]
                ):
                    raise ValueError("changed inputs")
                model = models / MODELS[obj - 1] / "textured_simple.obj"
                xyz, faces = triangles(model)
                observed = dict(annotations["tracks"][str(obj)])
                prev = None
                frames = []
                with tarfile.open(shard) as arc, ZipFile(source) as z:
                    slot = yaml.safe_load(arc.extractfile("meta.yml"))["ycb_ids"].index(
                        obj
                    )
                    k = np.asarray(json.loads(z.read("camera.json"))["intrinsics"])
                    for record in baseline["frames"]:
                        i = record["frame"]
                        with np.load(
                            io.BytesIO(
                                arc.extractfile(f"{cam}/labels_{i:06d}.npz").read()
                            )
                        ) as lab:
                            truth = polar_so3(
                                np.vstack((lab["pose_y"][slot], [0, 0, 0, 1]))
                            )
                        mask = np.uint8(decode_grid(z, "seg", f"{i:06d}") == obj)
                        depth = render(
                            xyz @ truth[:3, :3].T + truth[:3, 3], faces, k, *mask.shape
                        )
                        state = (
                            depth,
                            cv2.distanceTransform(mask, cv2.DIST_L2, 5),
                            truth,
                        )
                        pose = polar_so3(raw["poses"][i])
                        if prev is not None:
                            j, old_pose, old_state = prev
                            if i - j != record["interval"]:
                                raise ValueError("different SDK interval")
                            a, b = correspondences(
                                observed.get(j, []), observed.get(i, [])
                            )
                            audit = compare(
                                a,
                                b,
                                old_state,
                                state,
                                pose @ np.linalg.inv(old_pose),
                                k,
                            )
                            frames.append(
                                dict(
                                    frame=i,
                                    previous=j,
                                    interval_add_mm=record["perfect_previous"][
                                        "add_mm"
                                    ],
                                    **audit,
                                )
                            )
                        prev = i, pose, state
                results.append(
                    dict(
                        subject=sub,
                        recording=rec,
                        camera=cam,
                        target=obj,
                        sdk_sha256=baseline["sdk_sha256"],
                        model_sha256=sha(model),
                        reference_sha256=sha(shard),
                        observations_sha256=sha(matches),
                        frames=frames,
                    )
                )
    if scored or len(results) != 48:
        raise ValueError("incomplete original grasp roster")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("models", type=Path)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), allow_nan=False, separators=(",", ":")
        )
    )
