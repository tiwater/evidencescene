"""Depth-backed appearance checks tied to the initial raw view."""

import cv2
import numpy as np
from ._multiview_registration import (
    calibrated_crop,
    distance,
    lift,
    supported_depth,
    transform,
)


def descriptors(image, mask):
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 8:
        return np.empty((0, 2)), None
    x0, y0 = max(0, x - 8), max(0, y - 8)
    roi = np.s_[y0 : y + h + 8, x0 : x + w + 8]
    scale = 2
    crop = cv2.resize(
        image[roi], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    support = cv2.resize(
        mask[roi], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
    )
    features, desc = cv2.SIFT_create(
        nfeatures=300, contrastThreshold=0.012
    ).detectAndCompute(crop, support)
    if not features or desc is None:
        return np.empty((0, 2)), None
    uv = (np.array([f.pt for f in features]) + 0.5) / scale - 0.5 + [x0, y0]
    desc = np.sqrt(desc / np.maximum(1.0, desc.sum(axis=1, keepdims=True)))
    return uv, desc


class InitialViewWitness:
    """Require depth-backed appearance agreement through at most three raw views."""

    def __init__(self, multiview=False):
        self.initial = None
        self.anchors = []
        self.anchor_frames = []
        self.multiview = multiview
        self.last_anchor = None

    def assess(self, gray, depth, mask, k, pose):
        self.last_anchor = None
        if pose is None:
            return False, 0
        support, z = supported_depth(mask, depth)
        if not support.any():
            return False, 0
        gray, support, z, k = calibrated_crop(gray, support, z, k)
        uv, desc = descriptors(gray, support)
        if desc is None or len(uv) < 8:
            return False, 0
        x, y = np.rint(uv).astype(int).T
        valid = z[y, x] > 0
        pts = lift(uv[valid], z[y[valid], x[valid]], k)
        uv, desc = uv[valid], desc[valid]
        if len(uv) < 8:
            return False, 0
        if self.initial is None:
            self.initial = (desc, transform(pts, np.linalg.inv(pose)), pose.copy(), 0)
            self.anchors.append(self.initial)
            return True, len(pts)
        bf = cv2.BFMatcher()
        best = 0
        for index, (original, src, anchor_pose, level) in enumerate(self.anchors):
            forward = bf.knnMatch(original, desc, k=2)
            back = bf.match(desc, original)
            pairs = [
                a
                for a, b in forward
                if a.distance < 0.72 * b.distance
                and back[a.trainIdx].trainIdx == a.queryIdx
            ]
            if len(pairs) < 8:
                continue
            obj = src[[m.queryIdx for m in pairs]]
            dst = pts[[m.trainIdx for m in pairs]]
            pix = uv[[m.trainIdx for m in pairs]]
            projected = transform(obj, pose)
            xy = (
                projected[:, :2] / np.maximum(0.01, projected[:, 2:]) * k.diagonal()[:2]
                + k[:2, 2]
            )
            ok = (np.linalg.norm(projected - dst, axis=1) < 0.008) & (
                np.linalg.norm(xy - pix, axis=1) < 4
            )
            cells = np.unique(np.floor(pix[ok] / 8).astype(int), axis=0)
            best = max(best, int(ok.sum()))
            if not (
                len(cells) >= 6
                and np.linalg.eigvalsh(np.cov(cells.T)).min() > 1.5
                and ok.sum() >= 8
                and ok.mean() >= 0.6
            ):
                continue
            self.last_anchor = index
            if (
                self.multiview
                and level < 2
                and len(self.anchors) < 24
                and ok.sum() >= 12
            ):
                if min(distance(a[2], pose) for a in self.anchors) > 0.22:
                    self.anchors.append(
                        (
                            desc,
                            transform(pts, np.linalg.inv(pose)),
                            pose.copy(),
                            level + 1,
                        )
                    )
            return True, int(ok.sum())
        return False, best

    def check(self, frame, pose, index, digest):
        if index > 0 and self.initial is None:
            return dict(status="unsupported", matched_points=0, anchor=None)
        gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        old_size = len(self.anchors)
        matched, count = self.assess(
            gray, frame.depth_mm * 0.001, frame.mask, frame.intrinsics, pose
        )
        if len(self.anchors) > old_size:
            self.anchor_frames.append(
                dict(output_index=index, input_evidence_hash=digest)
            )
        ref = self.last_anchor
        return dict(
            status="initialized"
            if index == 0 and matched
            else "supported"
            if matched
            else "unsupported",
            matched_points=int(count),
            anchor=None
            if ref is None
            else dict(**self.anchor_frames[ref], hops=self.anchors[ref][3] + 1),
        )
