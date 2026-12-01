"""Evaluate projected samples against existing nearby native rays without depth interpolation."""

import cupy as cp
import numpy as np

from ._multiview_registration import lift


# Only pixels with a measured depth within the fixed radius can contribute to
# the surface score. A local lookup is sufficient even when the image has large holes.
_FOOTPRINT = cp.RawKernel(
    r"""
extern "C" __global__ void range_footprint(
    const unsigned short *depth, const unsigned char *mask, const unsigned char *rgb,
    int width, int height, unsigned char *sample, unsigned short *low,
    unsigned short *contact, unsigned char *membership, unsigned char *color) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    int x = i % width, y = i / width;
    int count = 0, consistent = 0, nearest = i, best = 5;
    bool interior = mask[i] != 0;
    unsigned short minimum = 65535;
    // Among equidistant native rays, the Euclidean distance transform
    // selects the lowest column then the lowest row.
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            int d2 = dx*dx + dy*dy;
            int px = x + dx, py = y + dy;
            if (d2 > 4 || px < 0 || px >= width || py < 0 || py >= height) continue;
            int j = py * width + px;
            if (abs(dx) <= 1 && abs(dy) <= 1 && !mask[j]) interior = false;
            int z = depth[j];
            if (!z) continue;
            ++count;
            if (z < minimum) minimum = z;
            if (mask[j] && abs(z - (int)depth[i]) < 15) ++consistent;
            if (d2 < best) { best = d2; nearest = j; }
        }
    }
    sample[i] = depth[i] && interior && consistent >= 3;
    bool valid = count >= 3;
    low[i] = valid ? minimum : 0;
    contact[i] = valid ? depth[nearest] : 0;
    membership[i] = valid ? mask[nearest] : 0;
    for (int k = 0; k < 3; ++k) color[3*i+k] = valid ? rgb[3*nearest+k] : 0;
}
""", "range_footprint")


def measured_footprint(depth, mask, color):
    h, w = depth.shape
    z = cp.asarray(depth, dtype=cp.uint16, order="C")
    foreground = cp.asarray(mask, dtype=cp.uint8, order="C")
    rgb = cp.asarray(color, dtype=cp.uint8, order="C")
    good = cp.empty_like(foreground)
    low, contact = cp.empty_like(z), cp.empty_like(z)
    membership, colors = cp.empty_like(foreground), cp.empty_like(rgb)
    _FOOTPRINT(((h*w + 255)//256,), (256,),
               (z, foreground, rgb, np.int32(w), np.int32(h), good, low, contact, membership, colors))
    return good.get(), low, contact, membership, colors


class SparseSurface:
    def __init__(self, frame):
        self.ready = False
        z = np.asarray(frame.depth_mm, dtype=np.uint16)
        mask = np.asarray(frame.mask > 0, np.uint8)
        h, w = z.shape
        if np.count_nonzero((z > 0) & (mask > 0)) < 64:
            return
        good, low, contact, membership, colors = measured_footprint(z, mask, frame.color_rgb)
        y, x = np.nonzero(good)
        if len(x) < 64:
            return
        cells = (y // 3) * ((w + 2) // 3) + x // 3
        ids = np.unique(cells, return_index=True)[1]
        if len(ids) > 1024:
            ids = ids[np.linspace(0, len(ids) - 1, 1024, dtype=int)]
        y, x = y[ids], x[ids]
        held = (x // 7 + 2 * (y // 7)) % 4 == 0
        if min(held.sum(), (~held).sum()) < 12:
            return
        xyz = lift(np.column_stack((x, y)), z[y, x] * 0.001, frame.intrinsics)
        values = np.column_stack((xyz, frame.color_rgb[y, x]))
        self.samples = [
            cp.asarray(values[take], dtype=cp.float32) for take in (~held, held)
        ]
        self.low, self.depth = low, contact
        self.mask, self.color = membership, colors
        self.intrinsics = np.asarray(frame.intrinsics, np.float32)
        self.ready = True
