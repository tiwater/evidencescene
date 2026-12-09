"""Recover a missing pose from measured RGB-D bearings without updating the primary map."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

WEIGHTS_SHA256 = "01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"


def load_model(path):
    import torch
    from torchvision.models.optical_flow import raft_small

    path = Path(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(
                "optical flow weights differ from the pinned pretrained model"
            )
    model = raft_small(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().cuda()


def crop(frame):
    x, y, w, h = cv2.boundingRect(np.uint8(frame.mask))
    size = max(w, h) * 1.8
    if min(w, h) < 4:
        return None
    center = np.array([x + (w - 1) * 0.5, y + (h - 1) * 0.5])
    scale = 224 / size
    origin = 111.5 - center * scale
    m = np.column_stack((np.eye(2) * scale, origin))
    image = cv2.warpAffine(frame.color_rgb, m, (224, 224))
    return image, scale, origin


def _dense_pair(left, right, model):
    import torch

    rgb = (
        torch.from_numpy(np.stack((left.image, right.image)))
        .to("cuda")
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 127.5
        - 1
    )
    with torch.inference_mode():
        return (
            model(rgb, rgb.flip(0), num_flow_updates=12)[-1]
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )


def _sample(field, uv):
    # cv2.remap supports at most 32767 rows, and the grid here has at most one point per exterior cell.
    mapping = uv.astype(np.float32)
    return cv2.remap(field, mapping[:, 0:1], mapping[:, 1:2], cv2.INTER_LINEAR)[:, 0]


@dataclass
class ForegroundCrop:
    image: np.ndarray
    scale: float
    origin: np.ndarray


@dataclass
class ForegroundSource:
    index: int
    digest: str
    pose: np.ndarray
    crop: ForegroundCrop
    pixels: np.ndarray
    colors: np.ndarray
    depths: np.ndarray

    @classmethod
    def observe(cls, frame, index, pose):
        region = crop(frame)
        if region is None:
            return None
        y, x = np.nonzero(frame.mask)
        if len(y) > 16_384:
            keep = np.linspace(0, len(y) - 1, 16_384, dtype=int)
            x, y = x[keep], y[keep]
        return cls(
            index,
            frame.evidence_hash,
            pose.copy(),
            ForegroundCrop(*region),
            np.column_stack((x, y)).astype(np.float32),
            frame.color_rgb[y, x],
            frame.depth_mm[y, x],
        )


def matched_points(source, current, frame, model):
    forward, reverse = _dense_pair(source.crop, current, model)
    p = source.pixels
    start = p * source.crop.scale + source.crop.origin
    end = start + _sample(forward, start)
    destination = (end - current.origin) / current.scale
    back = (end + _sample(reverse, end) - source.crop.origin) / source.crop.scale
    closure = np.linalg.norm(back - p, axis=1)
    x, y = np.rint(destination).astype(int).T
    height, width = frame.mask.shape
    inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
    x, y = x.clip(0, width - 1), y.clip(0, height - 1)
    photo = np.max(np.abs(source.colors.astype(int) - frame.color_rgb[y, x]), axis=1)
    valid = inside & (frame.mask[y, x] > 0) & (closure < 1.2) & (photo < 45)
    valid &= np.all((end >= 0) & (end < current.image.shape[0] - 1), axis=1)
    selected = np.flatnonzero(valid)
    px, py = p.astype(int).T
    cells = (py // 3) * ((width + 2) // 3) + px // 3
    order = selected[np.lexsort((photo[selected], closure[selected], cells[selected]))]
    keep = order[np.unique(cells[order], return_index=True)[1]]
    return (
        p[keep],
        destination[keep],
        source.depths[keep],
        frame.depth_mm[y[keep], x[keep]],
    )


def apply(p, xyz):
    return xyz @ p[:3, :3].T + p[:3, 3]


def errors(p, xyz, uv, k):
    xyz = apply(p, xyz)
    projected = xyz @ k.T
    xy = projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)
    return np.where(xyz[:, 2] > 0.05, np.linalg.norm(xy - uv, axis=1), np.inf)


def rotation_distance(a, b):
    return math.degrees(
        math.acos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))
    )


def agreement(a, b, center):
    return (
        rotation_distance(a, b) <= 8
        and np.linalg.norm(apply(a, center) - apply(b, center)) <= 0.010
    )


def fit(points, uv, k):
    ok, rot, tr, indices = cv2.solvePnPRansac(
        points,
        uv,
        k,
        None,
        iterationsCount=160,
        reprojectionError=2.0,
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or indices is None or len(indices) < 6:
        return None
    picked = indices.ravel()
    rot, tr = cv2.solvePnPRefineLM(points[picked], uv[picked], k, None, rot, tr)
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rot)[0]
    pose[:3, 3] = tr.ravel()
    return pose


def estimate(source, dest, z, anchor, k):
    valid = z > 0
    source, dest, z, anchor = source[valid], dest[valid], z[valid], anchor[valid]
    cells = np.floor(anchor / 6).astype(int)
    fold = (cells[:, 0] + cells[:, 1]) % 2
    xyz = (
        np.column_stack((source, np.ones(len(source))))
        @ np.linalg.inv(k).T
        * z[:, None]
    )
    if min(np.count_nonzero(fold == 0), np.count_nonzero(fold == 1)) < 8:
        return "too_few_ranges", None
    fits, medians = [], []
    for n in (0, 1):
        use = fold == n
        if (
            len(np.unique(cells[use], axis=0)) < 4
            or min(np.linalg.eigvalsh(np.cov(v[use].T))[0] for v in (source, dest)) < 9
        ):
            return "insufficient_spread", None
        proposal = fit(xyz[use], dest[use], k)
        if proposal is None:
            return "no_fit", None
        e = errors(proposal, xyz[~use], dest[~use], k)
        med = float(np.median(e))
        if med > 1.5 or np.mean(e <= 2) < 0.75:
            return "opposite_fold_rejected", None
        medians.append(med)
        fits.append(proposal)
    center = xyz.mean(axis=0)
    if not agreement(*fits, center):
        return "folds_disagree", None
    pose = fits[np.argmin(medians)]
    return "supported", dict(pose=pose, quality=max(medians), center=center)


def consistent(depth, mask, uv):
    h, w = mask.shape
    x, y = np.rint(uv).astype(int).T
    inner = (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
    x, y = x.clip(1, w - 2), y.clip(1, h - 2)
    z = depth[y, x].astype(float)
    hits = sum(
        ((mask[y + dy, x + dx]) & (np.abs(depth[y + dy, x + dx] - z) <= 15)).astype(int)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
    )
    return np.where(inner & (hits >= 5) & (z >= 80) & (z <= 4500), z * 0.001, 0.0)


def fit_motion(p, q, sd, td, k):
    f, forward = estimate(p, q, sd, p, k)
    r, reverse = estimate(q, p, td, p, k)
    reasons = [f, r]
    if reverse:
        reverse["center"] = apply(reverse["pose"], reverse["center"])
        reverse["pose"] = np.linalg.inv(reverse["pose"])
    arms = [a for a in (forward, reverse) if a is not None]
    if (
        forward
        and reverse
        and not all(
            agreement(forward["pose"], reverse["pose"], a["center"]) for a in arms
        )
    ):
        return None, reasons + ["conflict"]
    return (min(arms, key=lambda a: a["quality"])["pose"] if arms else None), reasons


class GapBearings:
    def __init__(self, weights):
        self.weights = Path(weights)
        self.model = None
        self.origin = None
        self.latest = None
        self.executor = ThreadPoolExecutor(max_workers=1)

    def refresh_anchors(self, observations):
        """Apply revisions to retained source poses without changing the source images."""

        def revised(view):
            if view is None:
                return None
            index, frame, _ = view
            row = observations.get(f"{index:06d}")
            if row is None:
                return view
            if row["input_evidence_hash"] != frame.evidence_hash:
                raise ValueError("a retained frame identity was reused")
            pose = row["camera_from_object"]
            return None if pose is None else (index, frame, np.array(pose, copy=True))

        shared = self.origin is self.latest
        self.origin = revised(self.origin)
        self.latest = self.origin if shared else revised(self.latest)
        if self.latest is None:
            self.latest = self.origin

    def observe(self, frame, index, primary):
        if primary is not None:
            view = (index, frame, np.array(primary, copy=True))
            self.latest = view
            if index == 0:
                self.origin = view
            return primary, None
        if self.latest is None:
            return None, None
        # OpenCV's thread-local RANSAC state must not influence subsequent primary updates.
        return self.executor.submit(self._recover, frame).result()

    def _recover(self, frame):
        region = crop(frame)
        if region is None:
            return None, None
        current = ForegroundCrop(*region)
        for view in (
            self.latest,
            self.origin if self.origin is not self.latest else None,
        ):
            if view is None:
                continue
            index, earlier, pose = view
            source = ForegroundSource.observe(earlier, index, pose)
            if source is None:
                continue
            if self.model is None:
                self.model = load_model(self.weights)
            p, q, _, _ = matched_points(source, current, frame, self.model)
            if len(p) < 16:
                continue
            sd = consistent(earlier.depth_mm, earlier.mask, p)
            td = consistent(frame.depth_mm, frame.mask, q)
            cv2.setRNGSeed(0)
            relative, reasons = fit_motion(p, q, sd, td, frame.intrinsics)
            if relative is not None and reasons == ["supported", "supported"]:
                return relative @ pose, dict(
                    source_frame=index,
                    source_hash=earlier.evidence_hash,
                    target_hash=frame.evidence_hash,
                    target_camera_from_source_camera=relative.tolist(),
                    source_camera_from_object=pose.tolist(),
                    matches=len(p),
                    flow_weights_sha256=WEIGHTS_SHA256,
                )
        return None, None

    @property
    def retained_ids(self):
        return {
            f"{view[0]:06d}" for view in (self.origin, self.latest) if view is not None
        }

    def close(self):
        self.executor.shutdown(wait=True)
        self.origin = self.latest = self.model = None
