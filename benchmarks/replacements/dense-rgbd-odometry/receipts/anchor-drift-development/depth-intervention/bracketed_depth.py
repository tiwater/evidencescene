"""Estimate missing ranges only where several mask-bounded opposing image rays agree."""

import cupy as cp
import cv2
import numpy as np

_INTERPOLATE = cp.RawKernel(
    r"""
extern "C" __global__ void interpolate(const unsigned short *z, const unsigned char *mask,
    const unsigned char *rgb, unsigned short *output, int height, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= height*width || !mask[i] || z[i]) return;
    int x=i%width, y=i/width;
    const int dx[4]={1,0,1,1},dy[4]={0,1,1,-1};
    float estimates[4]; int n=0;
    for (int axis=0;axis<4;++axis) {
        int ranges[2]={0,0}, steps[2]={0,0};
        for(int side=0;side<2;++side) {
            int sign=2*side-1;
            for (int d=1;d<=12;++d) {
                int xx=x+sign*d*dx[axis], yy=y+sign*d*dy[axis];
                if (xx<0 || xx>=width || yy<0 || yy>=height) break;
                int j=yy*width+xx;
                if (!mask[j]) break;
                int color=0;
                for (int c=0;c<3;++c) color=max(color,abs((int)rgb[3*i+c]-rgb[3*j+c]));
                if (color>32) break;
                if (z[j]) { ranges[side]=z[j]; steps[side]=d; break; }
            }
        }
        if (!ranges[0] || !ranges[1]) continue;
        int span=steps[0]+steps[1];
        if (abs(ranges[0]-ranges[1]) > 12+3*span) continue;
        estimates[n++]=span/(steps[1]/(float)ranges[0] + steps[0]/(float)ranges[1]);
    }
    // Hold one independent direction in reserve to check every interpolation.
    // Distinct opposing ray pairs only share the missing central pixel.
    if (n<3) return;
    float low=estimates[0],high=low,sum=low;
    for (int j=1;j<n;++j) {
        low=fminf(low,estimates[j]);high=fmaxf(high,estimates[j]);sum+=estimates[j];
    }
    if(high-low <= 3.f+0.003f*(sum/n)) output[i]=(unsigned short)__float2int_rn(sum/n);
}
""",
    "interpolate",
)


def complete(rgb, depth, mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if not w or not np.any(mask & (depth == 0)):
        return depth
    crop = np.s_[y : y + h, x : x + w]
    z = cp.asarray(np.ascontiguousarray(depth[crop]))
    out = z.copy()
    _INTERPOLATE(
        ((w * h + 127) // 128,),
        (128,),
        (
            z,
            cp.asarray(np.ascontiguousarray(mask[crop], dtype=np.uint8)),
            cp.asarray(np.ascontiguousarray(rgb[crop])),
            out,
            np.int32(h),
            np.int32(w),
        ),
    )
    result = depth.copy()
    result[crop] = out.get()
    return result
