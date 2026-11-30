"""Estimate local rigid contact motion and verify it against measured object rays."""

import cv2
import numpy as np
import torch

from ._context_rgbd_flow import crop
from ._multiview_registration import lift, rigid, transform
from ._scene_motion_link import image_points


def _sample(field, xy):
    return cv2.remap(field, xy[:, :1].astype(np.float32), xy[:, 1:].astype(np.float32),
                     cv2.INTER_LINEAR)[:, 0]


def _proposals(source, target):
    """Fit rigid motions to independent, spatially distributed depth correspondences."""
    if len(source) < 12:
        return []
    rng = np.random.default_rng(0)
    indices = rng.integers(len(source), size=(256, 3))
    a, b = source[indices], target[indices]
    center_a, center_b = a.mean(axis=1), b.mean(axis=1)
    u, singular, vt = np.linalg.svd((a - center_a[:, None]).transpose(0, 2, 1) @ (b - center_b[:, None]))
    rot = vt.transpose(0, 2, 1) @ u.transpose(0, 2, 1)
    vt[:, 2] *= np.sign(np.linalg.det(rot))[:, None]
    rot = vt.transpose(0, 2, 1) @ u.transpose(0, 2, 1)
    trans = center_b - (rot @ center_a[:, :, None])[:, :, 0]
    residual = (rot @ source.T).transpose(0, 2, 1) + trans[:, None] - target
    inliers = np.sum(residual ** 2, axis=-1) < .006 ** 2
    inliers[singular[:, 1] < .000015] = False
    result = []
    for _ in range(3):
        idx = np.argmax(inliers.sum(1))
        mask = inliers[idx].copy()
        if mask.sum() < 10:
            break
        result.append(rigid(source[mask], target[mask]))
        inliers[:, mask] = False
    return result


def estimate(previous, current, model):
    a, b = crop(previous), crop(current)
    if a is None or b is None:
        return None
    images = torch.from_numpy(np.stack((a[0], b[0]))).to('cuda').permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1
    with torch.inference_mode():
        flow = model(images, images.flip(0), num_flow_updates=12)[-1].permute(0, 2, 3, 1).cpu().numpy()
    mask = np.uint8(previous.mask > 0)
    current_mask = np.uint8(current.mask > 0)
    radius = max(12, round(max(cv2.boundingRect(mask)[2:]) * .40))
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    yy, xx = np.nonzero(dist < radius)
    # Sample object and contact region separately. A small object must still
    # contribute enough independent held-out rays to verify a context motion.
    selection = []
    for inside in (True, False):
        indices = np.flatnonzero((mask[yy, xx] > 0) == inside)
        selection.extend(indices[np.linspace(0, len(indices)-1, min(len(indices), 900), dtype=int)])
    yy, xx = yy[selection], xx[selection]
    p = np.column_stack((xx, yy))
    u = p * a[1] + a[2]
    v = u + _sample(flow[0], u)
    q = (v - b[2]) / b[1]
    h, w = mask.shape
    qi = np.rint(q).astype(int)
    keep = np.all((qi >= 0) & (qi < (w,h)), axis=1)
    keep &= np.all((u >= 1) & (u < 223) & (v >= 1) & (v < 223), axis=1)
    keep &= np.linalg.norm(v + _sample(flow[1], v) - u, axis=1) < max(1.0, 1.5*a[1])
    p, q, qi = p[keep], q[keep], qi[keep]
    x,y=p.T; j,k=qi.T
    z0, z1 = previous.depth_mm[y,x]*.001, current.depth_mm[k,j]*.001
    target = (mask[y,x] > 0) & (current_mask[k,j] > 0)
    context = (mask[y,x] == 0) & (current_mask[k,j] == 0)
    if not target.any():
        return None
    d0 = previous.depth_mm[(mask>0) & (previous.depth_mm>0)]
    d1 = current.depth_mm[(current_mask>0) & (current.depth_mm>0)]
    if not len(d0) or not len(d1):
        return None
    range0 = (z0 > 0) & (np.abs(z0 - np.median(d0)*.001) < .09)
    range1 = (z1 > 0) & (np.abs(z1 - np.median(d1)*.001) < .09)
    src = lift(p, z0, previous.intrinsics); dst = lift(q, z1, current.intrinsics)
    cells = p // 4
    hold = (cells[:,0]+2*cells[:,1]) % 3 == 0
    proposals = []
    for area in (target, context):
        fit = area & ~hold & range0 & range1
        proposals.extend(_proposals(src[fit],dst[fit]))
    if not proposals:
        return None
    # Test projections in both directions. A usable foreground range from
    # either camera constrains the motion even when the other range is missing.
    foreground = target & hold & (range0 | range1)
    if len(np.unique(cells[foreground],axis=0)) < 3:
        return None
    residuals = []
    for pose in proposals:
        forward = transform(src,pose); reverse = transform(dst,np.linalg.inv(pose))
        e0 = np.linalg.norm(image_points(forward,current.intrinsics)-q, axis=1)
        e1 = np.linalg.norm(image_points(reverse,previous.intrinsics)-p, axis=1)
        residual = np.maximum(np.where(range0,e0/2.,0),np.where(range1,e1/2.,0))
        residual = np.maximum(residual,np.where(range0 & range1,abs(forward[:,2]-z1)/.008,0))
        residuals.append(residual[foreground])
    metrics = np.array(residuals)
    quality = np.minimum(metrics, 3).mean(1)
    idx = np.argmin(quality)
    inliers = metrics[idx] < 1.5
    if inliers.mean() < .65 or len(np.unique(cells[foreground][inliers],axis=0)) < 3:
        return None
    return proposals[idx], dict(cells=len(np.unique(cells[foreground][inliers],axis=0)),
                                fraction=float(inliers.mean()), median=float(np.median(metrics[idx])))
