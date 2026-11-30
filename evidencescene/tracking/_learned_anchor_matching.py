"""Experimental learned RGB correspondences for bounded, depth-verified keyframes."""

import numpy as np
import torch
from lightglue import ALIKED, LightGlue


class LearnedAnchorMatcher:
    def __init__(self):
        self.extractor = ALIKED(max_num_keypoints=400).eval().cuda()
        self.matcher = LightGlue(features="aliked").eval().cuda()

    @torch.inference_mode()
    def extract(self, gray, mask):
        image = torch.as_tensor(gray, device="cuda").float()[None, None] / 255
        features = self.extractor.extract(image.expand(-1, 3, -1, -1), resize=None)
        pixels = features["keypoints"][0].cpu().numpy()
        height, width = mask.shape
        x, y = np.rint(pixels).astype(int).T
        good = np.flatnonzero(mask[y.clip(0, height - 1), x.clip(0, width - 1)])
        if len(good) < 8:
            return gray, pixels[good], None
        indices = torch.as_tensor(good, device=image.device)
        selected = {key: features[key][:, indices] for key in ("keypoints", "descriptors")}
        selected["image_size"] = features["image_size"]
        return gray, pixels[good], selected

    @torch.inference_mode()
    def match(self, first, second):
        matches = self.matcher({"image0": first, "image1": second})["matches"][0]
        a, b = matches.cpu().numpy().T
        return a, b
