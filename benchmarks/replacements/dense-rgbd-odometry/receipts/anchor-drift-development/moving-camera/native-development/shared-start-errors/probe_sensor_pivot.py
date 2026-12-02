"""Search a viewing-ray pivot using only earlier issued poses and registered RGB-D observations."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from replay_dex_observations import decode
from verify_surface_scores import directions
from evidencescene.tracking._sparse_measured_surface import SparseSurface


class MeasuredView:
    """CPU arrays for independently evaluating the GPU SDK's native measured footprint."""
    def __init__(self, frame):
        surface = SparseSurface(frame)
        self.ready = surface.ready
        if self.ready:
            self.samples = [s.get() for s in surface.samples]
            self.depth, self.low, self.color, self.mask = [
                v.get() for v in (surface.depth, surface.low, surface.color, surface.mask)]
            self.intrinsics = surface.intrinsics


def curves(source, current, relative, offsets):
    hypotheses = np.repeat(relative[None], len(offsets), axis=0)
    hypotheses[:, :3, 3] += offsets @ (relative[:3, :3] - np.eye(3)).T
    result = []
    for fold in range(2):
        free, support, rgb = (directions(source, current, hypotheses, fold)
                              + directions(current, source, np.linalg.inv(hypotheses), fold)).T
        result.append(.3*support + .7*rgb - .4*free)
    return result


def image_curves(first, current, relative, offsets):
    # The original mask is directly observed even when depth is unavailable.
    rgb, z, mask, k = first
    height, width = z.shape
    outside = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 3)
    motions = np.repeat(relative[None], len(offsets), axis=0)
    motions[:, :3, 3] += offsets @ (relative[:3, :3] - np.eye(3)).T
    transforms = np.linalg.inv(motions)
    result = []
    for points in current.samples:
        xyz = points[None, :, :3] @ transforms[:, :3, :3].transpose(0, 2, 1) + transforms[:, None, :3, 3]
        uvw = xyz @ k.T
        x, y = np.rint(uvw[:, :, :2] / np.maximum(.01, uvw[:, :, 2:])).astype(int).transpose(2, 0, 1)
        inside = (xyz[:, :, 2] > .01) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = x.clip(0, width-1), y.clip(0, height-1)
        overlap = inside & (outside[y, x] <= 2)
        matched = np.max(np.abs(rgb[y, x].astype(float) - points[None, :, 3:]), axis=2) < 45
        free = inside & ~overlap & (z[y, x] > 0) & (xyz[:, :, 2] < .001*z[y, x] + .01)
        result.append(overlap.mean(axis=1) + (overlap & matched).mean(axis=1) - free.mean(axis=1))
    return result


def choose(values):
    values = np.asarray(values)
    best = int(values[:, 0].min(axis=0).argmax())
    zero = values.shape[-1] // 2
    ok = (values[:, :, best] > .5).all() and ((values[:, :, best] - values[:, :, zero]) > .06).all()
    return dict(scores=values.tolist(), best=best, accepted=bool(ok))


def run(packet, trajectory):
    raw = json.loads(gzip.decompress(trajectory.read_bytes()))
    if hashlib.sha256(packet.read_bytes()).hexdigest() != raw["archive_sha256"]:
        raise ValueError("unexpected input packet")
    seed = recent = offsets = None
    gap = False
    reports = []
    with ZipFile(packet) as inputs:
        info = json.loads(inputs.read("camera.json"))
        k = np.asarray(info["intrinsics"], dtype=float)
        digest = hashlib.sha256(k.tobytes())
        if len(raw["poses"]) != info["frames"]:
            raise ValueError("stream lengths differ")
        for i, matrix in enumerate(raw["poses"]):
            stamp = f"{i:06d}"
            rgb = cv2.cvtColor(decode(inputs, f"rgb/{stamp}.jpg", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            z = decode(inputs, f"depth/{stamp}.png", cv2.IMREAD_UNCHANGED)
            mask = decode(inputs, f"seg/{stamp}.png", cv2.IMREAD_UNCHANGED) == raw["target"]
            h = hashlib.sha256(stamp.encode())
            for part in (rgb, z, mask):
                h.update(part)
            digest.update(h.digest())
            if i == 0:
                first_image = rgb, z, mask, k
                first_pose = None if matrix is None else np.asarray(matrix)
                y, x = np.nonzero(mask)
                ray = np.linalg.solve(k, [np.median(x), np.median(y), 1.])
                ray /= np.linalg.norm(ray)
            record = dict(frame=i)
            reports.append(record)
            if matrix is None:
                gap = True
                continue
            pose = np.asarray(matrix)
            current = MeasuredView(SimpleNamespace(color_rgb=rgb, mask=mask, depth_mm=z, intrinsics=k))
            if not current.ready:
                continue
            record["measured"] = True
            if seed is not None:
                j, view, reference = seed
                single = curves(view, current, pose @ np.linalg.inv(reference), offsets)
                record["first_surface"] = dict(source=j, **choose([single]))
                if j >= 8 and first_pose is not None:
                    photo = image_curves(first_image, current, pose @ np.linalg.inv(first_pose), offsets)
                    record["mixed"] = dict(sources=[0, j], **choose([single, photo]))
                if recent is not None:
                    j2, view2, reference2 = recent
                    other = curves(view2, current, pose @ np.linalg.inv(reference2), offsets)
                    record.update(sources=[j, j2], **choose([single, other]))
            if not gap:
                if seed is None:
                    seed = i, current, pose.copy()
                    z0 = float(np.median(current.samples[0][:, 2]))
                    offsets = np.linspace(-.25*z0, .25*z0, 17)[:, None] * ray
                elif i >= seed[0] + 8:
                    recent = i, current, pose.copy()
    if digest.hexdigest() != raw["decoded_inputs_sha256"]:
        raise ValueError("decoded stream changed")
    return dict(trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                decoded_inputs_sha256=digest.hexdigest(), offsets_m=None if offsets is None else offsets.tolist(), frames=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("trajectory", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.packet, args.trajectory), allow_nan=False))
