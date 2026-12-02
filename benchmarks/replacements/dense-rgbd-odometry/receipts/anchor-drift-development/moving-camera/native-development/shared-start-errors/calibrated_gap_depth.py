"""Calibrate a learned surface estimate to independent foreground range cells."""
import cv2
import numpy as np


def calibrated_depth(rgb, depth_mm, mask, prior):
    result = np.zeros(depth_mm.shape, np.uint16)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    measured = inner & (depth_mm >= 80) & (depth_mm <= 4500)
    if np.count_nonzero(measured) < 8:
        return result
    prediction = prior.infer(rgb)
    y, x = np.nonzero(measured & np.isfinite(prediction) & (prediction > .05))
    if len(x) < 8:
        return result
    stride = (depth_mm.shape[1] + 7) // 8
    cell = (y // 8) * stride + x // 8
    keys, start, count = np.unique(np.sort(cell), return_index=True, return_counts=True)
    ratios = np.log(depth_mm[y, x] * .001 / prediction[y, x])
    sorted_ratios = ratios[np.argsort(cell, kind="stable")]
    votes = np.array([np.median(sorted_ratios[i:i+n]) for i, n in zip(start, count)])
    parity = (keys // stride + keys % stride) % 2 == 0
    if min(parity.sum(), (~parity).sum()) < 4 or abs(np.median(votes[parity]) - np.median(votes[~parity])) > np.log(1.1):
        return result
    estimates = prediction * np.exp(np.median(votes)) * 1000
    usable = mask & np.isfinite(estimates) & (estimates >= 80) & (estimates <= 4500)
    result[usable] = np.rint(estimates[usable]).astype(np.uint16)
    return result
