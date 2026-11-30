"""Propose measured target motion from bidirectionally consistent local optical flow."""

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import raft_small
import hashlib
from pathlib import Path
from ._multiview_registration import rigid, lift, transform
from ._scene_motion_link import image_points

WEIGHTS_SHA256 = "01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"


def load_model(path):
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


def link(previous, current, model, *, certify=False):
    a, b = crop(previous), crop(current)
    if a is None or b is None:
        return None
    imgs = (
        torch.from_numpy(np.stack((a[0], b[0])))
        .to("cuda")
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 127.5
        - 1
    )
    with torch.inference_mode():
        flows = (
            model(imgs, imgs.flip(0), num_flow_updates=12)[-1]
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
    old = np.uint8(previous.mask > 0)
    z0 = previous.depth_mm
    z1 = current.depth_mm
    if not (old & (z0 > 0)).any() or not ((current.mask > 0) & (z1 > 0)).any():
        return None
    zmed = np.median(z0[(old > 0) & (z0 > 0)])
    zmed1 = np.median(z1[(current.mask > 0) & (z1 > 0)])
    radius = max(12, round(max(cv2.boundingRect(old)[2:]) * 0.30))
    expand = cv2.distanceTransform(1 - old, cv2.DIST_L2, 3) < radius
    y, x = np.nonzero(expand & (abs(z0.astype(float) - zmed) < 90))
    if len(x) < 30:
        return None
    ix = np.linspace(0, len(x) - 1, min(2000, len(x)), dtype=int)
    y, x = y[ix], x[ix]
    u = np.column_stack((x, y)) * a[1] + a[2]

    def sample(image, coord):
        return cv2.remap(
            image,
            coord[:, 0:1].astype(np.float32),
            coord[:, 1:2].astype(np.float32),
            cv2.INTER_LINEAR,
        )[:, 0]

    v = u + sample(flows[0], u)
    q = (v - b[2]) / b[1]
    qu, qv = np.rint(q).astype(int).T
    h, w = old.shape
    inside = (qu >= 0) & (qu < w) & (qv >= 0) & (qv < h)
    qu = qu.clip(0, w - 1)
    qv = qv.clip(0, h - 1)
    consistent = np.linalg.norm(v + sample(flows[1], v) - u, axis=1) < 1.5 * a[1]
    good = consistent & inside & (abs(z1[qv, qu].astype(float) - zmed1) < 90)
    p = np.column_stack((x[good], y[good]))
    q = q[good]
    if len(p) < 24:
        return None
    src = lift(p, previous.depth_mm[y[good], x[good]] * 0.001, previous.intrinsics)
    dst = lift(q, current.depth_mm[qv[good], qu[good]] * 0.001, current.intrinsics)
    inside_src = cv2.erode(old, np.ones((3, 3), np.uint8))[y[good], x[good]] > 0
    inside_dst = (
        cv2.erode(np.uint8(current.mask > 0), np.ones((3, 3), np.uint8))[
            qv[good], qu[good]
        ]
        > 0
    )
    on = inside_src & inside_dst
    ctx = (~inside_src) & (~inside_dst)
    cells = p // 6
    held = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
    if (on & held).sum() < 10:
        return None
    rng = np.random.default_rng(0)
    choices = []
    # Fit multiple independent rigid motions in the foreground and surrounding depth layer.
    for which in (on, ctx, on | ctx):
        inds = np.flatnonzero(which & ~held)
        for turn in range(3):
            if len(inds) < 10:
                break
            best = np.zeros(len(inds), bool)
            aa, bb = src[inds], dst[inds]
            for _ in range(60):
                ids = rng.choice(len(aa), 3, replace=False)
                candidate = rigid(aa[ids], bb[ids])
                supported = (
                    np.linalg.norm(transform(aa, candidate) - bb, axis=1) < 0.006
                )
                if supported.sum() > best.sum():
                    best = supported
            if best.sum() < 8:
                break
            choices.append(rigid(aa[best], bb[best]))
            inds = inds[~best]
    if not choices:
        return None
    check = on & held

    def cost(pose):
        measured = transform(src[check], pose)
        metric = np.linalg.norm(measured - dst[check], axis=1) / 0.008
        pixels = (
            np.linalg.norm(
                image_points(measured, current.intrinsics) - q[check], axis=1
            )
            / 2
        )
        return float(np.minimum(2.0, metric + pixels).mean())

    ranks = [cost(P) for P in choices]
    pose = choices[int(np.argmin(ranks))]
    if certify:
        predicted = transform(src[check], pose)
        residual = np.linalg.norm(predicted - dst[check], axis=1)
        reprojection = np.linalg.norm(image_points(predicted, current.intrinsics) - q[check], axis=1)
        good = (residual < 0.008) & (reprojection < 2.5)
        support = src[check][good]
        if (good.mean() < 0.65 or len(support) < 10
                or len(np.unique(cells[check][good], axis=0)) < 4):
            return None
        # A nearly collinear set cannot constrain rotation around its long axis.
        singular = np.linalg.svd(support - support.mean(axis=0), compute_uv=False)
        if singular[1] / np.sqrt(len(support)) < 0.003:
            return None
    return pose
