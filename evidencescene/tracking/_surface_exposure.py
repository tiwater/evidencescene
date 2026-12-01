"""Median RGB exposure offsets for batches of projected surface residuals."""

import numpy as np

# A block owns one color channel of one proposed pose. The registration
# surface has at most 900 samples. Non-fitting samples sort after all finite
# observations, so the middle ranks depend only on usable fitting pixels.
_KERNEL = r"""
extern "C" __global__ void correct(float* residuals, const bool* fit, int count, int width) {
    __shared__ float values[1024];
    __shared__ int usable;
    int lane = threadIdx.x;
    int channel = blockIdx.y + 1;
    float* rows = residuals + blockIdx.x * count * 7;
    if (lane == 0) usable = 0;
    __syncthreads();
    int votes = 0;
    for (int i = lane; i < width; i += blockDim.x) {
        float value = __int_as_float(0x7f800000);
        if (i < count) {
            const float* r = rows + i * 7;
            if (fit[i] && r[5] > 0.f && fabsf(r[4]) < .02f && fabsf(r[0]) < 5.f) {
                value = r[channel];
                ++votes;
            }
        }
        values[i] = value;
    }
    if (votes) atomicAdd(&usable, votes);
    __syncthreads();
    if (usable < 12) return;
    for (int span = 2; span <= width; span *= 2) {
        for (int stride = span / 2; stride > 0; stride /= 2) {
            for (int i = lane; i < width; i += blockDim.x) {
                int j = i ^ stride;
                if (j > i) {
                    float a = values[i], b = values[j];
                    if ((i & span) == 0 ? a > b : a < b) {
                        values[i] = b;
                        values[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    float median = .5f * (values[(usable-1)/2] + values[usable/2]);
    for (int i = lane; i < count; i += blockDim.x) rows[i*7 + channel] -= median;
}
"""


def correct_exposure(errors, fit, kernel):
    count = errors.shape[1]
    if not 0 < count <= 1024:
        raise ValueError("CUDA median requires between 1 and 1024 surface samples")
    width = 1 << (count - 1).bit_length()
    kernel(
        (errors.shape[0], 3),
        (min(256, width),),
        (errors, fit, np.int32(count), np.int32(width)),
    )
    return errors


def exposure_kernel():
    import cupy as cp

    return cp.RawKernel(_KERNEL, "correct")
