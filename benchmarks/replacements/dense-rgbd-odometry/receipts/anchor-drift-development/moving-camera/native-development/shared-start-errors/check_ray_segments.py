"""Find relative published motions that cannot reproduce tracked pixels at any permitted range."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def pixel_residual(motion, camera, source, destination):
    """Distance to the projection of the positive-depth part of a source ray segment."""
    rays = np.column_stack((source, np.ones(len(source)))) @ np.linalg.inv(camera).T
    direction = rays @ motion[:3, :3].T
    offset = motion[:3, 3]
    near = np.full(len(source), 0.10)
    far = np.full(len(source), 3.0)
    dz = direction[:, 2]
    crosses = dz != 0.0
    boundary = np.divide(1e-8 - offset[2], dz, out=np.zeros_like(dz), where=crosses)
    near = np.where(dz > 0, np.maximum(near, boundary), near)
    far = np.where(dz < 0, np.minimum(far, boundary), far)
    visible = (near <= far) & (crosses | (offset[2] >= 1e-8))

    def project(ranges):
        points = (direction * ranges[:, None] + offset) @ camera.T
        return points[:, :2] / np.maximum(points[:, 2:], 1e-8)

    first = project(near)
    segment = project(far) - first
    squared = np.sum(segment * segment, axis=1)
    along = np.sum((destination - first) * segment, axis=1)
    fraction = np.clip(np.divide(along, squared, out=np.zeros_like(along), where=squared > 0), 0, 1)
    delta = destination - first - fraction[:, None] * segment
    return np.where(visible, np.linalg.norm(delta, axis=1), np.inf)


def audit(packet, matches_file, trajectory):
    match_blob, pose_blob = matches_file.read_bytes(), trajectory.read_bytes()
    matches, issued = [json.loads(gzip.decompress(b)) for b in (match_blob, pose_blob)]
    with ZipFile(packet) as archive:
        info = json.loads(archive.read("camera.json"))
    for key in ("target", "archive_sha256"):
        if issued[key] != matches[key]:
            raise ValueError(f"different {key}")
    if hashlib.sha256(packet.read_bytes()).hexdigest() != issued["archive_sha256"]:
        raise ValueError("wrong observations")
    k = np.asarray(info["intrinsics"])
    accepted = {}
    reports = []
    for edge in matches["edges"]:
        i, j = edge["source"], edge["target"]
        if not 0 <= i < j < len(issued["poses"]):
            raise ValueError("noncausal or mismatched track")
        source, target = (issued["poses"][t] for t in (i, j))
        uv = np.asarray(edge["pixels"]).reshape(-1, 4)
        if source is None or target is None or len(uv) < 12:
            continue
        a, b = uv[:, :2], uv[:, 2:]
        x, y = np.rint(a).astype(int).T
        fold = (x // 7 + 2 * (y // 7)) % 4 == 0
        if min(fold.sum(), (~fold).sum()) < 6:
            continue
        motion = np.asarray(target) @ np.linalg.inv(source)
        residuals = [pixel_residual(motion, k, a, b), pixel_residual(np.linalg.inv(motion), k, b, a)]
        fractions = [float((residual[side] > 2.5).mean()) for residual in residuals for side in (fold, ~fold)]
        reports.append(dict(source=i, target=j, fractions=fractions))
        if min(fractions) >= 0.8:
            accepted.setdefault(j, []).append(i)
    flags = {frame: sources for frame, sources in accepted.items() if max(sources) - min(sources) >= 4}
    return dict(trajectory_sha256=hashlib.sha256(pose_blob).hexdigest(),
                matches_sha256=hashlib.sha256(match_blob).hexdigest(), flags=flags, edges=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("packet", "matches_file", "trajectory"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), allow_nan=False))
