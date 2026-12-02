"""Propose a planar rotation from polar appearance, with depth-plane tilt fixed by observations."""

import cv2
import numpy as np


def descriptor(mask, image, k, surface):
    normal, _, center = surface
    y, x = np.nonzero(mask)
    if len(x) < 40:
        return None
    rays = np.column_stack(
        ((x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1], np.ones(len(x)))
    )
    cosine = rays @ normal
    if min(abs(cosine)) < 0.08:
        return None
    scale = (center @ normal) / cosine
    if min(scale) <= 0:
        return None
    xyz = rays * scale[:, None]
    ex = np.cross([0.0, 1.0, 0.0], normal)
    if np.linalg.norm(ex) < 0.10:
        ex = np.cross([1.0, 0.0, 0.0], normal)
    ex /= np.linalg.norm(ex)
    basis = np.column_stack((ex, np.cross(normal, ex), normal))
    # The perspective area represented by an image pixel scales with z^2 / incidence.
    weights = scale**2 / abs(cosine)
    uv = (xyz - np.average(xyz, axis=0, weights=weights)) @ basis[:, :2]
    radii = np.linalg.norm(uv, axis=1)
    radii /= np.sqrt(np.average(radii**2, weights=weights))
    phi = np.arctan2(uv[:, 1], uv[:, 0])
    n = 72
    inds = np.floor((phi % (2 * np.pi)) * n / (2 * np.pi)).astype(int) % n
    radial = np.digitize(radii, [0.5, 1.0, 1.5])
    idx = radial * n + inds
    counts = np.bincount(idx, weights=weights, minlength=4 * n).reshape(4, n)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[y, x].astype(float)
    features = [counts / counts.sum()]
    # Color evidence is centered per view to tolerate a global exposure change.
    for channel in lab.T:
        signs = np.tanh((channel - np.average(channel, weights=weights)) / 20)
        value = np.bincount(idx, weights=signs * weights, minlength=4 * n).reshape(4, n)
        features.append(value / counts.sum())
    feat = np.stack(features)
    feat = (np.roll(feat, -1, axis=2) + 2 * feat + np.roll(feat, 1, axis=2)) * 0.25
    return basis, feat


def propose(first, now):
    base, a = first
    target, b = now
    hypotheses = []
    for mirror in (False, True):
        reflected = a[:, :, ::-1] if mirror else a
        for shift in range(a.shape[2]):
            cost = np.abs(np.roll(reflected, shift, axis=2) - b).sum()
            angle = 2 * np.pi * shift / a.shape[2]
            ca, sa = np.cos(angle), np.sin(angle)
            transform = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
            if mirror:
                transform = transform @ np.diag([1.0, -1.0, -1.0])
            hypotheses.append((cost, target @ transform @ base.T))
    hypotheses.sort(key=lambda h: h[0])
    best, rotation = hypotheses[0]
    alternative = next(
        c
        for c, r in hypotheses
        if np.trace(r @ rotation.T) < 1 + 2 * np.cos(np.deg2rad(30))
    )
    return rotation, float((alternative - best) / max(alternative, 1e-9))
