"""Compare rigid motion hypotheses against free space actually observed by a depth sensor."""

import cv2
import cupy as cp
import numpy as np
from ._multiview_registration import lift


class Surface:
    def __init__(self, frame):
        z = np.ascontiguousarray(frame.depth_mm, dtype=np.uint16)
        mask = np.uint8(frame.mask > 0)
        kernel = np.ones((3, 3), np.uint8)
        low = cv2.erode(z, kernel)
        high = cv2.dilate(z, kernel)
        good = (cv2.erode(mask, kernel) > 0) & (low > 0) & (high - low < 15)
        y, x = np.nonzero(good)
        self.ready = False
        if len(x) < 64:
            return
        # Use a regular sampling of measured object regions. Fit samples and
        # validation samples come from different original image cells.
        cell = np.column_stack((x // 3, y // 3))
        _, take = np.unique(cell, axis=0, return_index=True)
        if len(take) > 1024:
            take = take[np.linspace(0, len(take) - 1, 1024, dtype=int)]
        x, y = x[take], y[take]
        xyz = lift(np.column_stack((x, y)), z[y, x] * 0.001, frame.intrinsics)
        held = (x // 7 + 2 * (y // 7)) % 4 == 0
        if min(held.sum(), (~held).sum()) < 12:
            return
        rgb = frame.color_rgb[y, x]
        self.samples = [
            cp.asarray(np.column_stack((xyz[use], rgb[use])), dtype=cp.float32)
            for use in (~held, held)
        ]
        # Re-examine all original readings in withheld regions when comparing
        # the two finalists. The fit never sees any sample from these cells.
        vy, vx = np.nonzero(good)
        use = (vx // 7 + 2 * (vy // 7)) % 4 == 0
        vx, vy = vx[use], vy[use]
        if len(vx) > 4096:
            subset = np.linspace(0, len(vx) - 1, 4096, dtype=int)
            vx, vy = vx[subset], vy[subset]
        held_xyz = lift(np.column_stack((vx, vy)), z[vy, vx] * 0.001, frame.intrinsics)
        self.samples[1] = cp.asarray(
            np.column_stack((held_xyz, frame.color_rgb[vy, vx])), dtype=cp.float32
        )
        self.intrinsics = np.asarray(frame.intrinsics, dtype=np.float32)
        # Including non-target depth is essential. An occluder can hide a
        # predicted surface, whereas a farther return exposes empty space.
        self.low = cp.asarray(low)
        self.depth = cp.asarray(z)
        self.mask = cp.asarray(mask)
        self.color = cp.asarray(frame.color_rgb)
        self.ready = True


_EVALUATE = cp.RawKernel(
    r"""
extern "C" __global__ void observations(
 const float* samples, int n, const float* poses, const unsigned short* low,
 const unsigned short* depth, const unsigned char* mask, const unsigned char* rgb,
 int w, int h, float fx, float fy, float cx, float cy, float* out) {
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 int pose=blockIdx.y;
 if(j>=n) return;
 const float* p=poses+16*pose;
 const float* a=samples+6*j;
 float x=p[0]*a[0]+p[1]*a[1]+p[2]*a[2]+p[3];
 float y=p[4]*a[0]+p[5]*a[1]+p[6]*a[2]+p[7];
 float z=p[8]*a[0]+p[9]*a[1]+p[10]*a[2]+p[11];
 int u=__float2int_rn(fx*x/z+cx),v=__float2int_rn(fy*y/z+cy);
 float* o=out+(pose*n+j)*4;
 o[0]=o[1]=o[2]=o[3]=0;
 if(z<=0 || u<0 || u>=w || v<0 || v>=h) return;
 int i=w*v+u;
 if(!low[i]) return;
 o[0]=1;
 // Sensor noise and one-pixel projection uncertainty are already allowed
 // by the minimum-depth footprint and the 8 mm dead band.
 o[1]=fminf(4.f,fmaxf(0.f,(low[i]*.001f-z-.008f)/.015f));
 if(mask[i] && fabsf(depth[i]*.001f-z)<.012f) {
   o[2]=1;
   float e=fmaxf(fabsf(rgb[3*i]-a[3]),fmaxf(fabsf(rgb[3*i+1]-a[4]),fabsf(rgb[3*i+2]-a[5])));
   o[3]=e<35;
 }
}
""",
    "observations",
)


def direction(source, target, poses, held):
    samples = source.samples[int(held)]
    n = len(samples)
    P = cp.asarray(poses, dtype=cp.float32, order="C")
    out = cp.empty((len(P), n, 4), dtype=cp.float32)
    h, w = target.depth.shape
    k = target.intrinsics
    _EVALUATE(
        ((n + 127) // 128, len(P)),
        (128,),
        (
            samples,
            np.int32(n),
            P,
            target.low,
            target.depth,
            target.mask,
            target.color,
            np.int32(w),
            np.int32(h),
            k[0, 0],
            k[1, 1],
            k[0, 2],
            k[1, 2],
            out,
        ),
    )
    return out.mean(axis=1).get()
