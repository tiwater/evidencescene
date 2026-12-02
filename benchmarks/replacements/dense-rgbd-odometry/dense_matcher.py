"""Test periodic independently matched keyframes using the baseline's LoFTR weights."""

import cv2
import numpy as np

from experimental_views import (
    LandmarkViews,
    distance,
    lift,
    transform,
    supported_depth,
    calibrated_crop,
    direct,
    samples,
)


class MatchedKeyframes(LandmarkViews):
    def __init__(self, checkpoint):
        super().__init__(refine=True, recover=True, conditioned=True)
        import torch
        from kornia.feature import LoFTR

        torch.set_num_threads(2)
        self.matcher = LoFTR(pretrained=None).eval()
        self.matcher.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
        )
        self.bank = []
        self.recent_match = None

    def pair(self, view, current):
        import torch

        a, ma, za, ka, pa, _, _ = view
        b, mb, zb, kb, _, _, _ = current
        with torch.inference_mode():
            result = self.matcher({"image0": a, "image1": b})
        uv = result["keypoints0"].numpy()
        dest = result["keypoints1"].numpy()
        x, y = np.rint(uv).astype(int).T
        u, v = np.rint(dest).astype(int).T
        x, y = x.clip(0, ma.shape[1] - 1), y.clip(0, ma.shape[0] - 1)
        u, v = u.clip(0, mb.shape[1] - 1), v.clip(0, mb.shape[0] - 1)
        valid = (
            (ma[y, x] > 0)
            & (mb[v, u] > 0)
            & (za[y, x] > 0)
            & (zb[v, u] > 0)
            & (result["confidence"].numpy() > 0.25)
        )
        obj = transform(lift(uv[valid], za[y[valid], x[valid]], ka), np.linalg.inv(pa))
        pixels = dest[valid]
        z = zb[v[valid], u[valid]]
        pose = self._fit(obj, pixels, z, kb)
        if pose is None:
            return None
        err = np.linalg.norm(transform(obj, pose) - lift(pixels, z, kb), axis=1)
        ok = err < 0.006
        if ok.sum() < max(10, len(err) * 0.4):
            return None
        return pose, ok.sum()

    def prepare_image(self, img, mask):
        import torch

        return torch.from_numpy(img).float()[None, None] / 255

    def update(self, frame):
        previous = self.pose.copy()
        pose = super().update(frame)
        if self.bank and self.frame_index % 8 and pose is not None:
            return pose
        mask, depth = supported_depth(frame.mask, frame.depth_mm * 0.001)
        if mask.sum() < 20:
            return pose
        img = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        img, mask, depth, k = calibrated_crop(img, mask, depth, frame.intrinsics)
        tensor = self.prepare_image(img, mask)
        observation = (tensor, mask, depth, k, pose, None, self.frame_index)
        centers = [
            i
            for i in sorted(
                range(len(self.bank)),
                key=lambda i: distance(self.bank[i][4], self.pose),
            )[:2]
        ]
        if self.bank and 0 not in centers:
            centers.append(0)
        checks = [self.bank[i] for i in centers]
        if self.recent_match is not None:
            checks.append(self.recent_match)
        bestscore = 0
        best = None
        for view in checks:
            result = self.pair(view, observation)
            if result is None:
                continue
            proposal, count = result
            # Independently matched support at the oldest raw view reduces accumulated drift.
            quality = min(count, 80) / (1 + 0.001 * view[-1])
            if quality > bestscore:
                bestscore = quality
                best = proposal, view
        if best is not None:
            new, view = best
            new = direct(new, [view[5]], img, mask, depth, k)
            if pose is not None and self.last.pose is pose:
                correction = np.linalg.inv(new) @ pose
                self.last.landmarks = transform(self.last.landmarks, correction)
                pts, colors = self.last.dense
                self.last.dense = transform(pts, correction), colors
                self.last.pose = new
            pose = self.pose = new
            self.velocity = new @ np.linalg.inv(previous)
        if pose is not None:
            stored = (
                tensor,
                mask,
                depth,
                k,
                pose,
                samples(img, mask, depth, k, pose),
                self.frame_index,
            )
            self.recent_match = stored
            if len(self.bank) < 48 and (
                not self.bank or min(distance(v[4], pose) for v in self.bank) > 0.17
            ):
                self.bank.append(stored)
        return pose


from evidencescene.tracking._multiview_registration import PatchKeyframes
