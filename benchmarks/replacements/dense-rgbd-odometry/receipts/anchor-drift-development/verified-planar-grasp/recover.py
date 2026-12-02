"""Test metric relocalization from current depth and persistent foreground bearings."""

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def propose(original, live, k):
    if len(live) < 12:
        return None
    ids = np.array([int(v[1]) for v in live])
    a = np.asarray([original[j][2:] for j in ids])
    b = np.asarray([v[2:] for v in live])
    mask = b[:, 2] > 0
    a, b = a[mask], b[mask]
    if len(a) < 12:
        return None
    cells = np.floor(a[:, :2] / 5).astype(int)
    hold = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
    if (
        min(len(np.unique(cells[hold], axis=0)), len(np.unique(cells[~hold], axis=0)))
        < 3
        or (~hold).sum() < 7
    ):
        return None
    z = b[:, 2] * 0.001
    pts = np.column_stack(
        ((b[:, 0] - k[0, 2]) * z / k[0, 0], (b[:, 1] - k[1, 2]) * z / k[1, 1], z)
    )
    ok, r, t, inliers = cv2.solvePnPRansac(
        pts[~hold],
        np.ascontiguousarray(a[~hold, :2]),
        k,
        None,
        iterationsCount=128,
        reprojectionError=2.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return None
    fit = np.flatnonzero(~hold)[inliers.ravel()]
    r, t = cv2.solvePnPRefineLM(
        pts[fit], np.ascontiguousarray(a[fit, :2]), k, None, r, t
    )
    rot = cv2.Rodrigues(r)[0]
    placed = pts @ rot.T + t.ravel()
    pixels = placed @ k.T
    err = np.linalg.norm(
        pixels[:, :2] / np.maximum(0.001, pixels[:, 2:]) - a[:, :2], axis=1
    )
    ok = (placed[:, 2] > 0) & (err < 2.0)
    if ok[hold].mean() < 0.75 or np.median(err[hold]) > 1.25:
        return None
    known = (a[:, 2] > 0) & ok
    agrees = known & (abs(placed[:, 2] - a[:, 2] * 0.001) < 0.020)
    if len(np.unique(cells[agrees], axis=0)) < 3:
        return None
    motion = np.eye(4)
    motion[:3, :3] = rot.T
    motion[:3, 3] = -rot.T @ t.ravel()
    return motion, float(np.median(err[hold]))


def run(data, observations, paired, *, solver=propose):
    rows = json.loads((paired / "rows.json").read_text())
    expected = {(r["subject"], r["session"], r["camera"], r["target"]): r for r in rows}
    result = []
    with tarfile.open(paired / "paired-tracks.tar.gz") as bundle:
        for clip in json.loads((data / "plan.json").read_bytes()):
            source = data / "inputs" / clip["filename"]
            with ZipFile(source) as z:
                k = np.array(json.loads(z.read("camera.json"))["intrinsics"])
            trace = json.loads(
                gzip.decompress(
                    (observations / (source.stem + ".json.gz")).read_bytes()
                )
            )
            if (
                trace["source_sha256"]
                != hashlib.sha256(source.read_bytes()).hexdigest()
            ):
                raise ValueError(source)
            key = [clip[s] for s in ("subject", "session", "camera")]
            for target in clip["objects"]:
                raw = bundle.extractfile(
                    f"results/candidate/{'--'.join(key)}/{target}.json.gz"
                ).read()
                ref = expected.pop((*key, target))
                if (
                    hashlib.sha256(raw).hexdigest()
                    != ref["trajectory_sha256"]["sdk-cuda"]
                ):
                    raise ValueError(target)
                prior = json.loads(gzip.decompress(raw))["poses"]
                anchors = {}
                out = []
                for i, items in trace["tracks"][str(target)]:
                    if prior[i] is not None:
                        current = {p[1]: p for p in items if p[0] == i}
                        if current:
                            anchors[i] = current
                        continue
                    candidates = []
                    survival = {}
                    for j, origin in anchors.items():
                        if i - j > 64:
                            continue
                        live = [p for p in items if p[0] == j]
                        survival[j] = len(live)
                        estimate = solver(origin, live, k)
                        if estimate is not None:
                            candidates.append((estimate[0] @ prior[j], estimate[1], j))
                    chosen = None
                    if len(candidates) >= 2:
                        best = min(candidates, key=lambda v: v[1])[0]
                        # Compare predicted material positions at a measured observation, not camera origins.
                        pos = np.asarray([v[2:] for v in items if v[4] > 0])
                        if len(pos):
                            u, v, z = np.median(pos, axis=0)
                            z *= 0.001
                            point = np.array(
                                [
                                    (u - k[0, 2]) * z / k[0, 0],
                                    (v - k[1, 2]) * z / k[1, 1],
                                    z,
                                    1.0,
                                ]
                            )
                            local = np.linalg.solve(best, point)
                            if all(
                                Rotation.from_matrix(
                                    other[:3, :3] @ best[:3, :3].T
                                ).magnitude()
                                < np.deg2rad(12)
                                and np.linalg.norm(((other - best) @ local)[:3]) < 0.025
                                for other, _, _ in candidates
                            ):
                                chosen = best.tolist()
                    out.append(
                        dict(
                            frame=i,
                            anchor_tracks=survival,
                            verified_anchors=[v[2] for v in candidates],
                            proposal=chosen,
                        )
                    )
                result.append(
                    dict(
                        subject=key[0],
                        session=key[1],
                        camera=key[2],
                        target=target,
                        gaps=out,
                    )
                )
    if expected:
        raise ValueError("Incomplete target roster")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "observations", "paired", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    if a.mixed:
        from mixed_range import propose as solver
    else:
        solver = propose
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    a.output.write_text(
        json.dumps(run(a.data, a.observations, a.paired, solver=solver), indent=2)
        + "\n"
    )
