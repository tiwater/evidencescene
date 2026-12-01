"""Recover rigid motion from an image homography and a separately measured surface plane."""

from contextlib import ExitStack
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from kornia.feature import LoFTR
import evaluate_descriptor_gaps as ev
from first_view_descriptors import agreement, apply
from wide_baseline_gaps import match, view
from shared_material_reach import consistent

ROOT = ev.PC / "metric-plane-motion"


def plane(v, k):
    y, x = np.nonzero(v.mask)
    if len(x) < 40:
        return None
    chosen = np.linspace(0, len(y) - 1, min(900, len(y)), dtype=int)
    uv = np.column_stack((x[chosen], y[chosen]))
    depth = consistent(v.depth, v.mask, uv)
    use = depth > 0
    if use.sum() < 32:
        return None
    xyz = (np.column_stack((uv[use], np.ones(use.sum()))) @ np.linalg.inv(k).T) * depth[
        use, None
    ]
    tri = xyz[np.random.default_rng(3101).integers(len(xyz), size=(100, 3))]
    norms = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(norms, axis=1)
    if not np.any(size > 0.00002):
        return None
    normals = norms[size > 0.00002] / size[size > 0.00002, None]
    dist = np.einsum("ij,ij->i", normals, tri[size > 0.00002, 0])
    fits = abs(xyz @ normals.T - dist) < 0.003
    good = fits[:, np.argmax(fits.sum(axis=0))]
    if good.mean() < 0.70 or good.sum() < 28:
        return None
    center = np.mean(xyz[good], axis=0)
    _, sing, vectors = np.linalg.svd(xyz[good] - center, full_matrices=False)
    if sing[1] / np.sqrt(good.sum()) < 0.005:
        return None
    normal = vectors[-1]
    if normal @ center < 0:
        normal = -normal
    return normal, float(normal @ center), center


def rigid_from_h(h, k, plane):
    normal, d, center = plane
    # On the tangent plane the translational term in H = R + t n^T/d vanishes.
    _, _, basis = np.linalg.svd(normal[None, :], full_matrices=True)
    tangents = basis[1:].T
    g = np.linalg.solve(k, h @ k)
    for sign in (1, -1):
        u, s, vt = np.linalg.svd(sign * g @ tangents, full_matrices=False)
        if s[-1] < 1e-8 or s[0] / s[-1] > 1.15:
            return None
        unit = u @ vt
        rot = (
            np.column_stack((unit, np.cross(*unit.T)))
            @ np.column_stack((tangents, np.cross(*tangents.T))).T
        )
        pose = np.eye(4)
        pose[:3, :3] = rot
        pose[:3, 3] = d * ((sign * g / s.mean() - rot) @ normal)
        if apply(pose, center)[2] > 0.08:
            return pose
    return None


def lift(uv, k, surface):
    n, d, center = surface
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T
    dot = rays @ n
    z = np.divide(d, dot, out=np.full(len(uv), np.nan), where=dot > 0.05)
    return rays * z[:, None]


def solve(v, w, k, surface, p, q):
    if surface is None or len(p) < 16:
        return None, "few"
    planes = lift(p, k, surface)
    measured = consistent(v.depth, v.mask, p)
    # Visible range must confirm the plane within the matched object region.
    if (measured > 0).sum() < 4 or np.mean(
        abs(planes[measured > 0, 2] - measured[measured > 0]) < 0.008
    ) < 0.75:
        return None, "source_range"
    cells = (np.floor(p / 8).astype(int).sum(axis=1) % 2) == 0
    fits = []
    for fold in (cells, ~cells):
        if min(fold.sum(), (~fold).sum()) < 8 or any(
            np.linalg.eigvalsh(np.cov(uv[fold].T))[0] < 9 for uv in (p, q)
        ):
            return None, "few_cells"
        cv2.setRNGSeed(3101)
        h, _ = cv2.findHomography(p[fold], q[fold], cv2.RANSAC, 2.0)
        pose = rigid_from_h(h, k, surface) if h is not None else None
        if pose is None:
            return None, "nonrigid"
        moved = apply(pose, planes[~fold])
        hom = moved @ k.T
        hits = (moved[:, 2] > 0.08) & (
            np.linalg.norm(hom[:, :2] / np.maximum(hom[:, 2:], 1e-9) - q[~fold], axis=1)
            < 2.0
        )
        if hits.mean() < 0.70:
            return None, "unused_pixels"
        z = consistent(w.depth, w.mask, q[~fold])
        use = (z > 0) & hits
        if use.sum() >= 3 and np.mean(abs(moved[use, 2] - z[use]) < 0.012) < 0.75:
            return None, "target_range"
        fits.append(pose)
    if not agreement(*fits, surface[2]):
        return None, "disagreement"
    return fits[0], "supported"


def trace(packet, target, poses, model, prior):
    k = np.asarray(json.loads(packet.read("camera.json"))["intrinsics"], float)

    @lru_cache(maxsize=8)
    def frame(i):
        v = view(packet, i, target)
        return v, plane(v, k) if v is not None else None

    out = []
    anchors = []
    for i, pose in enumerate(poses):
        if pose is not None:
            anchors.append(i)
            continue
        row = dict(frame=i, result="abstain", attempts=[])
        out.append(row)
        old = prior[i]
        if old["result"] == "supplement":
            row.update(result="supplement", pose=old["pose"], prior_flow=True)
            continue
        if not anchors:
            continue
        cur, plane_b = frame(i)
        if cur is None:
            continue
        for j in dict.fromkeys(
            [anchors[-1], anchors[max(0, len(anchors) - 5)], anchors[0]]
        ):
            base, plane_a = frame(j)
            if base is None or plane_a is None or plane_b is None:
                continue
            p, q = match(model, base, cur)
            f, fw = solve(base, cur, k, plane_a, p, q)
            r, rv = solve(cur, base, k, plane_b, q, p)
            row["attempts"].append(
                dict(source=j, matches=len(p), forward=fw, reverse=rv)
            )
            if (
                f is not None
                and r is not None
                and agreement(f, np.linalg.inv(r), plane_a[2])
            ):
                row.update(result="supplement", source=j, pose=(f @ poses[j]).tolist())
                break
    return out


def smoke():
    k = np.array([[580.0, 0.0, 320.0], [0.0, 579.0, 240.0], [0.0, 0.0, 1.0]])
    n = np.array([0.3, 0.4, np.sqrt(0.75)])
    center = np.array([0.0, 0.0, 0.7])
    rot = cv2.Rodrigues(np.array([0.15, -0.27, 0.18]))[0]
    t = np.array([0.05, -0.01, 0.04])
    h = k @ (rot + np.outer(t, n) / (n @ center)) @ np.linalg.inv(k)
    for factor in (0.3, -1.5):
        got = rigid_from_h(h * factor, k, (n, n @ center, center))
        assert np.allclose(got[:3, :3], rot) and np.allclose(got[:3, 3], t)
    invalid = k @ np.diag([2.0, 0.3, 1.0]) @ np.linalg.inv(k)
    assert rigid_from_h(invalid, k, (n, n @ center, center)) is None


def collect(cache, weights):
    smoke()
    wd = ev.digest(weights)
    assert (
        wd
        == json.loads((ev.PC / "transfer-three-trackers/scores.json").read_bytes())[
            "native_identity"
        ]["checkpoint_sha256"]
    )
    model = LoFTR(pretrained=None)
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    )
    model = model.eval().cuda()
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True)
    for group in ("transfer", "grasped", "remaining"):
        f = ev.PC / "flow-gap-depth/measured" / (group + "-decisions.json.gz")
        prev = {
            r["stream"]: r
            for r in json.loads(gzip.decompress(f.read_bytes()))["tracks"]
        }
        rows = []
        with ExitStack() as stack:
            for name, folder, file, orig, _, _, source in ev.enrollment(
                cache, group, stack
            ):
                packet = cache / folder / "inputs" / file
                old = prev[name]
                assert (
                    ev.digest(packet) == orig["archive_sha256"] == old["archive_sha256"]
                    and old["baseline"] == source
                )
                with ZipFile(packet) as z:
                    target = int(name.split("/")[-1].split(".")[0])
                    events = (
                        trace(
                            z,
                            target,
                            orig["poses"],
                            model,
                            {e["frame"]: e for e in old["events"]},
                        )
                        if None in orig["poses"]
                        else []
                    )
                rows.append(
                    dict(
                        stream=name,
                        baseline=source,
                        archive_sha256=orig["archive_sha256"],
                        events=events,
                    )
                )
        report = dict(
            tracks=rows,
            source_sha256=ev.digest(Path(__file__)),
            prior_sha256=ev.digest(f),
            weights_sha256=wd,
        )
        (ROOT / (group + "-decisions.json.gz")).write_bytes(
            gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0)
        )
        print(group, len(rows), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    elif sys.argv[1] == "collect":
        collect(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == "score":
        ev.OUT = ROOT
        for group in ("transfer", "grasped", "remaining"):
            ev.score(Path(sys.argv[2]), group)
    else:
        raise ValueError("unknown stage")
