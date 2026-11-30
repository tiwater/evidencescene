"""Recover long-baseline keyframe links from reciprocal dense correspondences."""
from pathlib import Path

import cv2
import numpy as np
import torch
from romatch import tiny_roma_v1_outdoor

from ._multiview_registration import lift, transform


class DenseRevisit:
    def __init__(self, tracker):
        self.sparse_pair = tracker.pair
        self.fit = tracker._fit
        hub = Path(torch.hub.get_dir())
        encoder = torch.hub.load(
            str(hub / "verlab_accelerated_features_main"), "XFeat", source="local"
        ).net.cuda()
        weights = torch.load(hub / "checkpoints/tiny_roma_v1_outdoor.pth",
                             map_location="cpu", weights_only=True)
        self.matcher = tiny_roma_v1_outdoor(device="cuda", weights=weights, xfeat=encoder).eval()
        self.matcher.exact_softmax = True

    @torch.inference_mode()
    def pair(self, view, current):
        local = self.sparse_pair(view, current)
        if local is not None:
            return local
        (image, _, _), ma, za, ka, pa, _, _ = view
        (target, _, _), mb, zb, kb, _, _, _ = current
        images = torch.as_tensor(np.stack((image, target)), device="cuda")[:, None].float() / 255
        warp, confidence = self.matcher.match(images, images.flip(0))
        h, w = target.shape
        # PyTorch grid_sample uses centers of pixels with align_corners=False.
        uv = ((warp[..., 2:] + 1) * .5 * warp.new_tensor([w, h]) - .5).cpu().numpy()
        confidence = confidence.cpu().numpy()
        corners = cv2.goodFeaturesToTrack(image, 400, .002, 4, mask=ma)
        if corners is None:
            return None
        src = corners[:, 0]
        x, y = np.rint(src).astype(int).T
        seed = uv[0, y, x].copy()
        u, v = np.rint(seed).astype(int).T
        valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        u, v = u.clip(0, w - 1), v.clip(0, h - 1)
        valid &= (confidence[0,y,x] > .25) & (confidence[1,v,u] > .25)
        valid &= np.linalg.norm(uv[1,v,u] - src, axis=1) < 3
        valid &= (za[y,x] > 0) & (mb[v,u] > 0)
        if valid.sum() < 12:
            return None
        src, seed, x, y = src[valid], seed[valid], x[valid], y[valid]
        opts = dict(winSize=(13,13), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        dst, fw, _ = cv2.calcOpticalFlowPyrLK(image, target, src, seed.copy(), **opts)
        back, rv, _ = cv2.calcOpticalFlowPyrLK(target, image, dst, src.copy(), **opts)
        u, v = np.rint(dst).astype(int).T
        valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        u, v = u.clip(0, w - 1), v.clip(0, h - 1)
        valid &= (fw.ravel() > 0) & (rv.ravel() > 0) & (mb[v,u] > 0) & (zb[v,u] > 0)
        valid &= np.linalg.norm(back - src, axis=1) < 1.5
        valid &= np.linalg.norm(dst - seed, axis=1) < 4
        src3 = transform(lift(src[valid], za[y[valid],x[valid]], ka), np.linalg.inv(pa))
        dst, z = dst[valid], zb[v[valid],u[valid]]
        pose = self.fit(src3, dst, z, kb)
        if pose is None:
            return None
        err = np.linalg.norm(transform(src3, pose) - lift(dst, z, kb), axis=1)
        cells = len(np.unique(np.floor(dst[err < .006] / 7), axis=0))
        return (pose, cells) if cells >= 8 and (err < .006).mean() >= .5 else None
