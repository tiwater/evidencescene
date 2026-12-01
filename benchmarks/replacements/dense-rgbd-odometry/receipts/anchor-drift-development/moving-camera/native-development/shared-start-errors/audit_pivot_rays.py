"""Explain initial-image reprojection using annotated motion and corrected native rays after inference."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from probe_sensor_pivot import MeasuredView, image_curves
from changed_dex_errors import COHORTS, DEV, polar_so3, scoring_data
from pivot_attribution import fit_offset
from replay_dex_observations import decode
from prepare import render, triangles

HERE = Path(__file__).resolve().parent


def visibility(first, surface, k, current_render, initial_render, relative):
    image, _, mask, _ = first
    h, w = mask.shape
    result = []
    for samples in surface.samples:
        uv = samples[:, :3] @ k.T
        x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
        z = current_render[y, x]
        valid = np.isfinite(z)
        points = np.stack((x[valid], y[valid], np.ones(valid.sum())), axis=1) @ np.linalg.inv(k).T
        origin = ((points * z[valid, None]) - relative[:3, 3]) @ np.linalg.inv(relative[:3, :3]).T
        uvw = origin @ k.T
        px, py = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int).T
        inside = (origin[:, 2] > 0) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
        px, py = px.clip(0, w-1), py.clip(0, h-1)
        ref = initial_render[py, px]
        silhouette = inside & np.isfinite(ref)
        front = silhouette & (np.abs(origin[:, 2] - ref) <= .012)
        labeled = inside & mask[py, px]
        color = np.max(np.abs(image[py, px].astype(float) - samples[valid, 3:]), axis=1) < 45
        result.append(dict(rays=len(samples), current_rendered=int(valid.sum()), silhouette=int(silhouette.sum()),
                           original_mask=int(labeled.sum()), original_surface=int(front.sum()),
                           self_occluded=int((silhouette & (origin[:, 2] > ref + .012)).sum()),
                           visible_labeled=int((front & labeled).sum()), visible_color_matches=int((front & labeled & color).sum())))
    return result


def audit(cache):
    trajectory = HERE / "published-gauge-probe/trial.json.gz"
    receipt = json.loads((trajectory.parent / "scores.json").read_bytes())
    blob = trajectory.read_bytes()
    if hashlib.sha256(blob).hexdigest() != receipt["sha256"]:
        raise ValueError("unscored trajectory")
    raw = json.loads(gzip.decompress(blob))
    subject, scene, cam, filename = receipt["stream"].split("/")
    target = int(filename.split(".")[0])
    root = cache / "partial-depth-oracle" / f"{scene}-{cam}-{target}"
    lock = json.loads((root / "plan.json").read_bytes())
    suffix, = [s for s, folder in COHORTS.items() if folder == lock["folder"]]
    dev = DEV / "dex-development"
    prior = json.loads((dev / ("local-dex-pairs-e88bf9c" + suffix) / "archived-native-accuracy.json").read_bytes())
    row, = [r for r in json.loads((dev / prior["native_receipt"] / "rows.json").read_bytes())
            if (r["subject"], r["session"], r["camera"], r["target"]) == (subject, scene, cam, target)]
    truth, mesh = scoring_data(cache, lock["folder"], subject, scene, cam, target, raw["frames"], row, {})
    poses = [polar_so3(p) for p in raw["poses"]]
    center0 = truth[0][:3, :3] @ mesh.mean(axis=0) + truth[0][:3, 3]
    motion, residual = {}, {}
    for i in range(1, len(poses)):
        if poses[i] is not None and truth[i] is not None:
            motion[i] = poses[i] @ np.linalg.inv(poses[0])
            residual[i] = (motion[i][:3, :3] @ center0 + motion[i][:3, 3]
                           - truth[i][:3, :3] @ mesh.mean(axis=0) - truth[i][:3, 3])
    fit, _ = fit_offset(motion, residual, [i for i in motion if i % 2 == 0],
                        center0[:, None] / np.linalg.norm(center0))
    measured = cache / lock["folder"] / "inputs" / lock["original_packet"]
    corrected = root / lock["variants"]["correct_measured"]
    if (hashlib.sha256(measured.read_bytes()).hexdigest() != raw["archive_sha256"]
            or not corrected.stem.endswith(hashlib.sha256(corrected.read_bytes()).hexdigest())):
        raise ValueError("different sensor or corrected depth")
    rows = []
    with ZipFile(measured) as a, ZipFile(corrected) as b:
        k = np.array(json.loads(a.read("camera.json"))["intrinsics"])
        def load(i):
            stem = f"{i:06d}"
            rgb = cv2.cvtColor(decode(a, f"rgb/{stem}.jpg", 1), cv2.COLOR_BGR2RGB)
            z = decode(a, f"depth/{stem}.png", -1)
            mask = decode(a, f"seg/{stem}.png", -1) == target
            return rgb, z, mask, k
        model_file = cache / "partial-depth-oracle/models" / lock["mesh"] / "textured_simple.obj"
        if hashlib.sha256(model_file.read_bytes()).hexdigest() != lock["mesh_sha256"]:
            raise ValueError("different target mesh")
        vertices, faces = triangles(model_file)
        initial = load(0)
        def model_depth(index):
            ref = truth[index]
            return render(vertices @ ref[:3, :3].T + ref[:3, 3], faces, k, *initial[1].shape)
        initial_depth = model_depth(0)
        for i in sorted(motion):
            if i % 2 == 0:
                continue
            rgb, z, mask, _ = load(i)
            view = MeasuredView(SimpleNamespace(color_rgb=rgb, depth_mm=z, mask=mask, intrinsics=k))
            if not view.ready:
                continue
            alternative = decode(b, f"depth/{i:06d}.png", -1)
            updated = []
            changes = []
            for group in view.samples:
                samples = group.astype(np.float64)
                projected = samples[:, :3] @ k.T
                x, y = np.rint(projected[:, :2] / projected[:, 2:]).astype(int).T
                if not np.allclose(samples[:, 2] * 1000, z[y, x], atol=.001):
                    raise ValueError("surface samples do not map back to the original depth rays")
                depth = alternative[y, x] * .001
                if not np.all(depth > 0):
                    raise ValueError("oracle removed a native return")
                changes.append(dict(rays=len(y), replaced=int((alternative[y, x] != z[y, x]).sum()),
                                    median_native_minus_corrected_mm=float(np.median(z[y, x].astype(float) - alternative[y, x]))))
                samples[:, :3] *= (depth / samples[:, 2])[:, None]
                updated.append(samples)
            scores = {}
            for arm, surface in (("native", view), ("corrected", SimpleNamespace(samples=updated))):
                scores[arm] = {}
                for name, m, delta in (("issued", motion[i], np.zeros(3)), ("radial", motion[i], fit),
                                       ("true", truth[i] @ np.linalg.inv(truth[0]), np.zeros(3))):
                    scores[arm][name] = np.asarray(image_curves(initial, surface, m, delta[None])).ravel().tolist()
            visible = visibility(initial, view, k, model_depth(i), initial_depth, truth[i] @ np.linalg.inv(truth[0]))
            rows.append(dict(frame=i, changes=changes, scores=scores, true_visibility=visible))
    return dict(stream=receipt["stream"], sdk_sha256=receipt["sha256"], annotated_radial_fit_m=fit.tolist(),
                corrected_depth_sha256=hashlib.sha256(corrected.read_bytes()).hexdigest(), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2, allow_nan=False))
