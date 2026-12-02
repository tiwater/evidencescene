"""Follow a bounded set of replenished target pixels and attempt causal bearing recovery."""

import argparse
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from temporal_landmarks import recover

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "verified-planar-grasp"))
sys.path.insert(0, str(HERE.parent / "depth-intervention"))
from observations import crop, link
from transfer_reentry import COHORTS


def replenish(view, used):
    tile, mask, _, _ = view
    interior = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    y, x = np.nonzero(interior)
    if not len(y):
        return np.empty((0, 2), np.float32)
    # Choose one textured representative per crop cell; keep existing identities whenever possible.
    grid = 8
    cells = (y // grid) * 24 + x // grid
    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    strength = cv2.cornerMinEigenVal(gray, 5)[y, x]
    order = np.lexsort((-strength, cells))
    first = order[np.unique(cells[order], return_index=True)[1]]
    if used.size:
        px, py = np.clip(used.astype(int), 0, 191).T
        first = first[~np.isin(cells[first], (py // grid) * 24 + px // grid)]
    return np.column_stack((x[first], y[first])).astype(np.float32)


class Flow:
    def __init__(self, weights):
        from evidencescene.tracking._context_rgbd_flow import load_model

        self.model = load_model(weights)

    def __call__(self, previous, current, old):
        import torch

        images = (
            torch.from_numpy(np.stack([previous[0], current[0]]))
            .cuda()
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            / 127.5
            - 1
        )
        with torch.inference_mode():
            flows = (
                self.model(images, images.flip(0), num_flow_updates=12)[-1]
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )

        def sample(flow, p):
            return cv2.remap(flow, p[:, 0:1], p[:, 1:2], cv2.INTER_LINEAR)[:, 0]

        new = old + sample(flows[0], old)
        ix, iy = np.rint(new).astype(int).T
        inside = (ix >= 0) & (iy >= 0) & (ix < 192) & (iy < 192)
        in_target = current[1][iy.clip(0, 191), ix.clip(0, 191)] > 0
        back = new + sample(flows[1], new)
        return inside & in_target & (np.linalg.norm(back - old, axis=1) < 1.25), new


def read_track(packet, obj, correspondence):
    obs = []
    previous = None
    ids = np.empty((0, 2), int)
    points = np.empty((0, 2), np.float32)
    with ZipFile(packet) as z:
        info = json.loads(z.read("camera.json"))
        for i in range(info["frames"]):

            def pixels(path):
                return cv2.imdecode(np.frombuffer(z.read(path), np.uint8), -1)

            mask = pixels(f"seg/{i:06d}.png") == obj
            rgb = cv2.cvtColor(pixels(f"rgb/{i:06d}.jpg"), cv2.COLOR_BGR2RGB)
            view = crop(rgb, mask.astype(np.uint8))
            if view is None:
                ids, points = ids[:0], points[:0]
                previous = None
                continue
            if previous is not None and len(points):
                valid, positions = correspondence(previous, view, points)
                valid &= i - ids[:, 0] <= 64
                ids, points = ids[valid], positions[valid]
            if not i % 3 or len(points) < 12:
                fresh = replenish(view, points)
                ids = np.vstack(
                    (
                        ids,
                        np.column_stack(
                            (np.full(len(fresh), i), np.arange(len(fresh)))
                        ),
                    )
                )
                points = np.vstack((points, fresh))
            # Perspective zoom can place multiple old features in a newly tiny cell.
            # The 192 by 192 crop and 64-frame lifetime bound the observation bank.
            uv = (points - view[2]) / view[3]
            x, y = np.rint(uv).astype(int).T
            dep = pixels(f"depth/{i:06d}.png")
            valid = (x >= 0) & (y >= 0) & (x < dep.shape[1]) & (y < dep.shape[0])
            block = np.column_stack((ids[valid], uv[valid], dep[y[valid], x[valid]]))
            obs.append((i, block))
            previous = view
    return obs, np.asarray(info["intrinsics"])


def run(cache, method, weights, triangulate=False):
    cv2.setNumThreads(1)
    flow = Flow(weights) if method == "raft" else link
    output = []
    for suffix, folder in COHORTS.items():
        root = cache / folder
        receipts = (
            HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        )
        manifest = {
            (r["subject"], r["session"], r["camera"], r["target"]): r["candidate"][
                "trajectory_sha256"
            ]
            for r in json.loads((receipts / "summary.json").read_bytes())["rows"]
        }
        with tarfile.open(receipts / "candidate-tracks.tar.gz") as tf:
            for clip in json.loads((root / "plan.json").read_bytes()):
                sub, rec, cam = (clip[k] for k in ("subject", "session", "camera"))
                if sub not in ("20200709-subject-01", "20200813-subject-02"):
                    raise ValueError("unexpected development roster")
                packet = root / "inputs" / clip["filename"]
                digest = hashlib.sha256(packet.read_bytes()).hexdigest()
                for obj in clip["objects"]:
                    key = f"{sub}/{rec}/{cam}/{obj}.json.gz"
                    data = tf.extractfile(key).read()
                    sha = hashlib.sha256(data).hexdigest()
                    row = json.loads(gzip.decompress(data))
                    if digest != row["archive_sha256"] or sha != manifest.pop(
                        (sub, rec, cam, obj)
                    ):
                        raise ValueError(
                            "unexpected original observation or pose history"
                        )
                    poses = row["poses"]
                    absent = [i for i, p in enumerate(poses) if p is None]
                    # Skip only streams where a causal recovery can never have both an outage and history.
                    gaps = {i: {"stage": "insufficient_history"} for i in absent}
                    if absent and any(p is not None for p in poses[: max(absent)]):
                        cv2.setRNGSeed(0)
                        observations, k = read_track(packet, obj, flow)
                        gaps = recover(observations, poses, k, triangulate=triangulate)
                    output.append(
                        {
                            "name": key,
                            "cohort": folder,
                            "raw_sha256": sha,
                            "input_sha256": digest,
                            "gaps": gaps,
                        }
                    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--triangulate", action="store_true")
    p.add_argument("cache", type=Path)
    p.add_argument("--method", choices=("lk", "raft"), required=True)
    p.add_argument("--weights", type=Path)
    print(
        json.dumps(run(**vars(p.parse_args())), separators=(",", ":"), allow_nan=False)
    )
