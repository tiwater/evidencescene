"""Experimental long-baseline registration with externally supplied XFeat weights."""

from pathlib import Path
import sys

import cv2
import numpy as np

from experimental_views import LandmarkViews, direct, lift, transform, rigid


class DescriptorTracker(LandmarkViews):
    def __init__(self, checkout):
        super().__init__(refine=True, recover=True, conditioned=True)
        import torch
        from os import environ

        if torch.cuda.is_available() and environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("Run this experimental comparator on CPU")
        torch.set_num_threads(1)
        sys.path.insert(0, str(Path(checkout).resolve()))
        from modules.xfeat import XFeat

        self.encoder = XFeat(top_k=600, detection_threshold=0.008)
        self.bank = []
        self.last_support = 0

    def features(self, image, support):
        import torch

        x, y, w, h = cv2.boundingRect(support)
        if min(w, h) < 6:
            return None
        extent = max(w, h) + 20
        scale = 224 / extent
        affine = np.array(
            [
                [scale, 0, 112 - (x + w / 2) * scale],
                [0, scale, 112 - (y + h / 2) * scale],
            ]
        )
        crop = cv2.warpAffine(image, affine, (224, 224), flags=cv2.INTER_LINEAR)
        with torch.inference_mode():
            feats = self.encoder.detectAndCompute(
                torch.from_numpy(crop).float()[None, None] / 255
            )[0]
        uv = (feats["keypoints"].numpy() - affine[:, 2]) / scale
        u, v = np.rint(uv).astype(int).T
        valid = (u >= 0) & (u < image.shape[1]) & (v >= 0) & (v < image.shape[0])
        valid &= (
            support[v.clip(0, image.shape[0] - 1), u.clip(0, image.shape[1] - 1)] > 0
        )
        return uv[valid], feats["descriptors"].numpy()[valid]

    def solve_view(self, view, target, depth, k):
        obj, desc, _ = view
        uv, current = target
        if min(len(obj), len(uv)) < 6:
            return None
        similarity = desc @ current.T
        idx = similarity.argmax(1)
        valid = (similarity.argmax(0)[idx] == np.arange(len(obj))) & (
            similarity.max(1) > 0.70
        )
        if valid.sum() < 6:
            return None
        xy = uv[idx[valid]]
        x, y = np.rint(xy).astype(int).T
        z = depth[y, x]
        src = obj[valid]
        ok = z > 0
        src, xy, z = src[ok], xy[ok], z[ok]
        if len(z) < 6:
            return None
        dst = lift(xy, z, k)
        # Three-dimensional hypotheses tolerate nearly coplanar texture on a container.
        rng = np.random.default_rng(7)
        triples = rng.integers(len(z), size=(96, 3))
        a, b = src[triples], dst[triples]
        at, bt = a.mean(1), b.mean(1)
        u, _, vt = np.linalg.svd(
            (a - at[:, None]).transpose(0, 2, 1) @ (b - bt[:, None])
        )
        rot = vt.transpose(0, 2, 1) @ u.transpose(0, 2, 1)
        vt[np.linalg.det(rot) < 0, 2, :] *= -1
        rot = vt.transpose(0, 2, 1) @ u.transpose(0, 2, 1)
        trans = bt - (rot @ at[:, :, None])[:, :, 0]
        err = np.linalg.norm(
            src @ rot.transpose(0, 2, 1) + trans[:, None] - dst, axis=2
        )
        best = (err < 0.006).sum(1).argmax()
        keep = err[best] < 0.006
        if keep.sum() < max(6, 0.35 * len(z)):
            return None
        pose = rigid(src[keep], dst[keep])
        return int(keep.sum()), pose

    def update(self, frame):
        prior = self.pose.copy()
        pose = super().update(frame)
        if self.frame_index % 4 and self.bank and pose is not None:
            return pose
        image = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        from experimental_views import supported_depth, samples, distance

        mask, depth = supported_depth(frame.mask, frame.depth_mm * 0.001)
        features = self.features(image, mask)
        if features is None:
            return pose
        k = frame.intrinsics
        best = 0
        matched = None
        for index, view in enumerate(self.bank):
            result = self.solve_view(view, features, depth, k)
            if result is None:
                continue
            count, proposal = result
            # Prefer observations close to initialization when they explain a
            # comparable number of visible correspondences.
            quality = count / (1 + 0.08 * index)
            if quality > best:
                best = quality
                matched = view, proposal
        if matched is not None:
            view, proposal = matched
            new = direct(proposal, [view[2]], image, mask, depth, k)
            if pose is None or distance(new, pose) < 0.6 or best >= 12:
                self.velocity = new @ np.linalg.inv(prior)
                if self.last is not None and self.last.pose is pose:
                    # Keep newly made keyframes in the corrected tracking gauge.
                    correction = np.linalg.inv(new) @ pose
                    self.last.landmarks = transform(self.last.landmarks, correction)
                    xyz, colors = self.last.dense
                    self.last.dense = transform(xyz, correction), colors
                    self.last.pose = new
                pose = self.pose = new
        if pose is not None and (not self.bank or (best < 18 and len(self.bank) < 64)):
            uv, desc = features
            x, y = np.rint(uv).astype(int).T
            z = depth[y, x]
            ok = z > 0
            if ok.sum() >= 8:
                obj = transform(lift(uv[ok], z[ok], k), np.linalg.inv(pose))
                self.bank.append((obj, desc[ok], samples(image, mask, depth, k, pose)))
        return pose
