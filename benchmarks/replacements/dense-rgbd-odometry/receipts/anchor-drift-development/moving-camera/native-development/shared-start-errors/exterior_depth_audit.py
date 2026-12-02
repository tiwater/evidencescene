"""Capture public same-ray exterior coincidences, then separately evaluate against rendered depth."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from replay_dex_observations import decode


def read_camera_frame(packet, index, target):
    depth = decode(packet, f"depth/{index:06d}.png", -1).astype(np.int32)
    mask = decode(packet, f"seg/{index:06d}.png", -1) == target
    exterior = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    return depth, mask, exterior


def summarize_depth(depth, mask):
    samples = depth[mask]
    return dict(count=int(mask.sum()), depth_mm_q10_50_90=np.percentile(samples, [10, 50, 90]).tolist() if len(samples) else [])


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def capture(path, target):
    records = []
    initial = previous = None
    with ZipFile(path) as packet:
        info = json.loads(packet.read("camera.json"))
        for i in range(info["frames"]):
            depth, mask, exterior = view = read_camera_frame(packet, i, target)
            native = mask & (depth > 0)
            eligible, reject, foreground = [np.zeros(mask.shape, bool) for _ in range(3)]
            views = []
            for j, ref in ((0, initial), (i-1, previous)):
                if ref is None or (views and j == views[-1]["source"]):
                    continue
                ref_depth, _, ref_exterior = ref
                delta = depth - ref_depth
                common = (exterior & ref_exterior & (depth > 0) & (ref_depth > 0))[::8, ::8]
                stable = np.abs(delta[::8, ::8][common]) <= 12
                admission = len(stable) >= 100 and stable.mean() >= 0.8
                views.append(dict(source=j, sites=len(stable), stable=int(stable.sum()), admitted=bool(admission)))
                if admission:
                    usable = native & ref_exterior & (ref_depth > 0)
                    eligible |= usable
                    reject |= usable & (abs(delta) <= 12)
                    foreground |= usable & (delta < -12)
            records.append(dict(frame=i, references=views, native=summarize_depth(depth, native),
                                eligible=summarize_depth(depth, eligible), coincident=summarize_depth(depth, reject),
                                foreground=summarize_depth(depth, foreground),
                                coincident_indices=np.flatnonzero(reject).tolist()))
            if i == 0:
                initial = view
            previous = view
    return dict(archive_sha256=sha(path), target=target, frames=records)


def evaluate(path, measured, annotation, mesh, camera):
    from changed_dex_errors import DEV
    from prepare import render, triangles
    import yaml

    raw = json.loads(gzip.decompress(measured.read_bytes()))
    if sha(path) != raw["archive_sha256"]:
        raise ValueError("different public packet")
    vertices, faces = triangles(mesh)
    rows = []
    with ZipFile(path) as packet, tarfile.open(annotation) as truth:
        info = json.loads(packet.read("camera.json"))
        k = np.asarray(info["intrinsics"])
        slot = yaml.safe_load(truth.extractfile("meta.yml"))["ycb_ids"].index(raw["target"])
        for i, row in enumerate(raw["frames"]):
            if i != row["frame"]:
                raise ValueError("frame mismatch")
            with np.load(io.BytesIO(truth.extractfile(f"{camera}/labels_{i:06d}.npz").read())) as labels:
                pose = labels["pose_y"][slot]
            if not np.any(pose):
                continue
            depth, mask, _ = read_camera_frame(packet, i, raw["target"])
            ref = render(vertices @ pose[:, :3].T + pose[:, 3], faces, k, *mask.shape)
            usable = (ref > 0) & np.isfinite(ref) & mask & (depth > 0)
            reject = np.zeros(mask.shape, bool)
            reject.flat[row["coincident_indices"]] = True
            if reject.sum() != row["coincident"]["count"] or np.any(reject & ~(mask & (depth > 0))):
                raise ValueError("wrong public selection")
            errors = abs(depth - 1000 * ref)
            good = errors <= 12
            bins = {}
            for key, selected in (("all", usable), ("retained", usable & ~reject), ("removed", usable & reject)):
                err = errors[selected]
                bins[key] = dict(accurate=int((good & selected).sum()), inaccurate=int((~good & selected).sum()),
                                 error_mm_q50_90=np.percentile(err, [50, 90]).tolist() if len(err) else [])
            rows.append(dict(frame=i, **bins))
    return dict(selection_sha256=sha(measured), annotation_sha256=sha(annotation), mesh_sha256=sha(mesh), frames=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    public = sub.add_parser("capture")
    public.add_argument("packet", type=Path)
    public.add_argument("target", type=int)
    scorer = sub.add_parser("evaluate")
    for name in ("packet", "selection", "annotation", "mesh"):
        scorer.add_argument(name, type=Path)
    scorer.add_argument("camera")
    args = parser.parse_args()
    if args.action == "capture":
        result = capture(args.packet, args.target)
    else:
        result = evaluate(args.packet, args.selection, args.annotation, args.mesh, args.camera)
    print(json.dumps(result, allow_nan=False))
