"""Relocalize a visible subset of measured target texture against an earlier view."""

import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import lift, rigid, transform
from ._scene_motion_link import image_points


_PATCH_COST = cp.RawKernel(
    r"""
extern "C" __global__ void match(const float* src,const float* dst,const unsigned char* mask_a,
 const unsigned char* mask_b,const int* xy,const int width,const int height,const int n,float* costs){
 int task=blockIdx.x*blockDim.x+threadIdx.x;
 if(task>=n*289)return;
 int idx=task/289, offset=task%289;
 int x=xy[2*idx],y=xy[2*idx+1],dx=offset%17-8,dy=offset/17-8;
 int hits=0;float a=0,b=0,aa=0,bb=0,ab=0;
 for(int j=-3;j<=3;j++)for(int i=-3;i<=3;i++){
   int x1=x+i,y1=y+j,x2=x+i+dx,y2=y+j+dy;
   if(x1<0||x1>=width||y1<0||y1>=height||x2<0||x2>=width||y2<0||y2>=height)continue;
   int u=y1*width+x1,v=y2*width+x2;
   if(!mask_a[u]||!mask_b[v])continue;
   float m=src[u],k=dst[v];hits++;a+=m;b+=k;aa+=m*m;bb+=k*k;ab+=m*k;
 }
 float cost=2;
 if(hits>=27){
    float f=aa-a*a/hits,g=bb-b*b/hits;
    if(f>25*hits && g>25*hits)cost=1-(ab-a*b/hits)/sqrtf(f*g);
 }
 costs[task]=cost;
}
""",
    "match",
)


def distinct_patches(first, second, mask_a, mask_b, pts):
    """Find offset-unique correlations using only samples inside both object masks."""
    h, w = first.shape
    n = len(pts)
    cost = cp.empty((n, 289), cp.float32)
    _PATCH_COST(
        ((n * 289 + 127) // 128,),
        (128,),
        (
            cp.asarray(np.ascontiguousarray(first, dtype=np.float32)),
            cp.asarray(np.ascontiguousarray(second, dtype=np.float32)),
            cp.asarray(np.ascontiguousarray(mask_a, dtype=np.uint8)),
            cp.asarray(np.ascontiguousarray(mask_b, dtype=np.uint8)),
            cp.asarray(np.ascontiguousarray(pts, dtype=np.int32)),
            np.int32(w),
            np.int32(h),
            np.int32(n),
            cost,
        ),
    )
    cost = cost.get()
    slots = np.arange(289)
    winner = np.argmin(cost, axis=1)
    distinct = (
        (slots % 17 - winner[:, None] % 17) ** 2
        + (slots // 17 - winner[:, None] // 17) ** 2
    ) >= 9
    runner = np.min(np.where(distinct, cost, 2.0), axis=1)
    error = cost[np.arange(n), winner]
    shift = np.column_stack((winner % 17 - 8, winner // 17 - 8))
    return pts + shift, (error < 0.18) & (runner - error > 0.06) & np.all(
        abs(shift) < 8, axis=1
    )


def patch_link(previous, current):
    """Fit and check a rigid transform on disjoint spatial cells of matched RGB-D."""
    shared = (previous.mask > 0) & (current.mask > 0)
    x, y, w, h = cv2.boundingRect(shared.astype(np.uint8))
    if min(w, h) < 8:
        return None
    x0, y0 = max(x - 12, 0), max(y - 12, 0)
    roi = np.s_[y0 : y + h + 12, x0 : x + w + 12]
    a, b = [
        cv2.cvtColor(f.color_rgb[roi], cv2.COLOR_RGB2GRAY) for f in (previous, current)
    ]
    ma, mb = previous.mask[roi] > 0, current.mask[roi] > 0
    da, db = previous.depth_mm[roi], current.depth_mm[roi]
    # Start near both silhouettes, then use the original target samples for matching.
    eligible = (
        ma & (da > 0) & (cv2.dilate(mb.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    )
    strength = cv2.cornerMinEigenVal(a, 5)
    j, i = np.nonzero(eligible & (strength > 1e-5))
    if len(i) < 16:
        return None
    cell = (j // 4) * ((w + 27) // 4) + (i // 4)
    order = np.lexsort((-strength[j, i], cell))
    take = order[np.unique(cell[order], return_index=True)[1]]
    pts = np.column_stack((i[take], j[take]))
    pts = pts[:: max(1, (len(pts) + 511) // 512)]
    if len(pts) < 12:
        return None
    match, ok = distinct_patches(a, b, ma, mb, pts)
    h, w = a.shape
    ok &= (
        (match[:, 0] >= 0) & (match[:, 1] >= 0) & (match[:, 0] < w) & (match[:, 1] < h)
    )
    pts, match = pts[ok], match[ok]
    if len(pts) < 12:
        return None
    ret, rev = distinct_patches(b, a, mb, ma, match)
    selected = (
        rev
        & (np.linalg.norm(ret - pts, axis=1) <= 1)
        & (db[match[:, 1], match[:, 0]] > 0)
    )
    pts, match = pts[selected], match[selected]
    if len(pts) < 12:
        return None
    offset = np.array([x0, y0])
    src = lift(pts + offset, da[pts[:, 1], pts[:, 0]] * 0.001, previous.intrinsics)
    dst = lift(match + offset, db[match[:, 1], match[:, 0]] * 0.001, current.intrinsics)
    # Group spatially correlated samples and keep a separate validation subset.
    cells = (pts + offset) // 6
    held = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
    if min(held.sum(), (~held).sum()) < 4:
        return None
    a3, b3 = src[~held], dst[~held]
    tol = 0.003 + 0.002 * float(np.median(b3[:, 2])) ** 2
    rng = np.random.default_rng(0)
    best = np.zeros(len(a3), bool)
    for triple in rng.integers(len(a3), size=(80, 3)):
        block = a3[triple]
        if (
            np.linalg.norm(np.cross(block[1] - block[0], block[2] - block[0]))
            < 2 * tol**2
        ):
            continue
        pose = rigid(block, b3[triple])
        inlier = np.linalg.norm(transform(a3, pose) - b3, axis=1) < tol
        if inlier.sum() > best.sum():
            best = inlier
    if best.sum() < max(6, 0.65 * len(a3)):
        return None
    pose = rigid(a3[best], b3[best])
    predicted = transform(src[held], pose)
    err = np.linalg.norm(predicted - dst[held], axis=1)
    px = np.linalg.norm(
        image_points(predicted, current.intrinsics) - (match[held] + offset), axis=1
    )
    good = (err < tol) & (px < 1.6)
    if good.mean() < 0.75 or len(np.unique(cells[held][good], axis=0)) < 3:
        return None
    support = np.vstack((a3[best], src[held][good]))
    axes = np.linalg.svd(support - support.mean(0), compute_uv=False)
    # The second lever arm limits angular observability of a 3-D point fit.
    arm = axes[1] / np.sqrt(len(support))
    if arm < max(0.004, 2 * np.median(err[good])):
        return None
    return pose, dict(
        method="mutual_visible_rgbd_patches",
        source_hash=previous.evidence_hash,
        target_hash=current.evidence_hash,
        fit_points=int(best.sum()),
        verified_cells=len(np.unique(cells[held][good], axis=0)),
        lever_arm_m=float(arm),
        median_validation_mm=float(np.median(err[good]) * 1000),
    )
