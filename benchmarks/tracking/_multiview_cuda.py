"""CUDA linearization and block-reduced normal-system assembly for RGB-D and edges.

Each block accumulates robust residuals across cached keyframe arrays, reduces
deterministically in shared memory to one 31-double row per block, and returns
the compact block sums to the host for the small 6x6 rigid-pose solve.
"""

from collections import OrderedDict

import cv2
import numpy as np

from ._multiview_registration import (
    SPARSE_DIRECT_WEIGHT,
    SPARSE_EDGE_WEIGHT,
    appearance,
    sparse_normal_terms,
)

_SOURCE = r"""
// Each warp computes one squared RootSIFT distance. Adjacent lanes read
// consecutive descriptor components, and only the chosen indices leave the GPU.
extern "C" __global__ void descriptor_distances(const float *a, const float *b,
                                                 int n, int m, int dim, float *out) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int pair=t/32,lane=t%32;
    if(pair>=n*m) return;
    const float *left=a+(pair/m)*dim, *right=b+(pair%m)*dim;
    float sum=0;
    for(int d=lane;d<dim;d+=32) {
        float delta=left[d]-right[d];
        sum+=delta*delta;
    }
    for(int step=16;step>0;step/=2) sum+=__shfl_down_sync(0xffffffff,sum,step);
    if(lane==0) out[pair]=sum;
}

extern "C" __global__ void descriptor_ratio(const float *dist,int n,int m,int *chosen) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float first=1e30f,second=1e30f;
    int best=-1;
    for(int j=0;j<m;++j) {
        float d=dist[i*m+j];
        if(d<first) {second=first;first=d;best=j;}
        else if(d<second) second=d;
    }
    if(best<0 || first>=0.81f*second) {chosen[i]=-1;return;}
    for(int k=0;k<n;++k) {
        float other=dist[k*m+best];
        if(other<first || (other==first && k<i)) {chosen[i]=-1; return;}
    }
    chosen[i]=best;
}


extern "C" __global__ void dilate_mask(const unsigned char *mask, unsigned char *dilated,
                                        int h, int w, int xmin, int ymin, int xmax, int ymax) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h*w) return;
    int x=i%w,y=i/w;
    // No pixel outside the three-pixel halo can see a nonzero input.
    if(x<xmin || x>=xmax || y<ymin || y>=ymax) {dilated[i]=0; return;}
    unsigned char value=0;
    for(int v=max(0,y-3); v<=min(h-1,y+3); ++v)
        for(int u=max(0,x-3); u<=min(w-1,x+3); ++u)
            value=max((int)value,(int)mask[v*w+u]);
    dilated[i]=value;
}

__device__ int reflect101(int i,int length) {
    if(length==1) return 0;
    const int period=2*(length-1);
    i=(i%period+period)%period;
    return min(i,period-i);
}

template<typename Depth> __device__ void condition_pixel(const unsigned char *raw,
    const unsigned char *dilated, const Depth *mm, unsigned char *support,
    double *out, int h, int w) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h*w) return;
    int x=i%w,y=i/w;
    unsigned char inside=dilated[i];
    // Eroding by a 7x7 square and then a 5x5 square equals an 11x11 erosion.
    for(int v=max(0,y-5); inside && v<=min(h-1,y+5); ++v)
        for(int u=max(0,x-5); inside && u<=min(w-1,x+5); ++u)
            inside=min((int)inside,(int)dilated[v*w+u]);
    out[i]=mm[i]*.001;
    support[i]=inside;
    if(!inside || (raw[i] && mm[i]>0)) return;
    double sum=0,square=0;
    int n=0;
    for(int v=y-2;v<=y+2;++v)
        for(int u=x-2;u<=x+2;++u) {
            int j=reflect101(v,h)*w+reflect101(u,w);
            if(raw[j] && mm[j]>0) {
                double z=mm[j]*.001;
                ++n; sum+=z; square+=z*z;
            }
        }
    if(n>=5 && square/n-(sum/n)*(sum/n)<.004*.004) out[i]=sum/n;
    else support[i]=0;
}


extern "C" __global__ void condition_depth(const unsigned char *raw,
    const unsigned char *dilated, const double *mm, unsigned char *support,
    double *out, int h, int w) {
    condition_pixel(raw, dilated, mm, support, out, h, w);
}

extern "C" __global__ void condition_depth_u16(const unsigned char *raw,
    const unsigned char *dilated, const unsigned short *mm, unsigned char *support,
    double *out, int h, int w) {
    condition_pixel(raw, dilated, mm, support, out, h, w);
}

extern "C" __global__ void sparse_surface_depth(
    const unsigned char *mask, const double *z,
    int h_full, int w_full,
    int d_left, int d_top, int d_w, int d_h,
    int bx, int by, int bw, int bh,
    double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bw * bh) return;
    int x = bx + i % bw, y = by + i / bw;
    int cx = x - d_left, cy = y - d_top;
    double center = z[cy * d_w + cx];
    double values[5] = {center, center, center, center, center};
    const int dx[4] = {1, 0, 1, 1}, dy[4] = {0, 1, 1, -1};
    for (int d = 0; d < 4; ++d) {
        int x0 = x - dx[d], x1 = x + dx[d];
        int y0 = y - dy[d], y1 = y + dy[d];
        if (x0 < 0 || x1 >= w_full || y0 < 0 || y1 < 0 || y0 >= h_full || y1 >= h_full)
            continue;
        int cx0 = x0 - d_left, cx1 = x1 - d_left;
        int cy0 = y0 - d_top, cy1 = y1 - d_top;
        if (cx0 < 0 || cx1 >= d_w || cy0 < 0 || cy1 < 0 || cy0 >= d_h || cy1 >= d_h)
            continue;
        int j = cy0 * d_w + cx0, k = cy1 * d_w + cx1;
        double a = z[j], b = z[k];
        double sum_ab = __dadd_rn(a, b);
        double inv_ab = __dadd_rn(__ddiv_rn(1.0, fmax(a, 1e-12)), __ddiv_rn(1.0, fmax(b, 1e-12)));
        double inv_c2 = __ddiv_rn(2.0, fmax(center, 1e-12));
        if (mask[j] && mask[k] && center > 0.0 && a > 0.0 && b > 0.0 &&
            fabs(__dsub_rn(a, center)) < 0.009 &&
            fabs(__dsub_rn(b, center)) < 0.009 &&
            fabs(__dsub_rn(inv_ab, inv_c2)) < 0.0065) {
            values[d + 1] = __ddiv_rn(__dmul_rn(2.0 * a, b), fmax(sum_ab, 1e-12));
        }
    }
    for (int j = 1; j < 5; ++j) {
        double v = values[j];
        int k = j;
        while (k > 0 && v < values[k - 1]) {
            values[k] = values[k - 1];
            --k;
        }
        values[k] = v;
    }
    out[i] = values[2];
}

__device__ void project(const double *s, const double *p, const double *k,
                        double *q, double &u, double &v) {
    for (int i=0; i<3; ++i)
        q[i]=p[4*i]*s[0]+p[4*i+1]*s[1]+p[4*i+2]*s[2]+p[4*i+3];
    double z=fmax(0.01,q[2]);
    u=q[0]/z*k[0]+k[2];
    v=q[1]/z*k[4]+k[5];
}

__device__ void accumulate(double *out, const double *q, double x, double y,
                           double z, double residual, double width) {
    double j[6]={q[1]*z-q[2]*y,q[2]*x-q[0]*z,q[0]*y-q[1]*x,x,y,z};
    double w=1.0/(1.0+(residual/width)*(residual/width));
    int slot=0;
    for (int a=0; a<6; ++a) {
        for (int b=a; b<6; ++b) out[slot++]+=w*j[a]*j[b];
        out[21+a]-=w*j[a]*residual;
    }
}

__device__ void reduce_block_31(const double *acc, double *block_out) {
    __shared__ double sh_warp[4][31];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    for (int a = 0; a < 31; ++a) {
        double val = acc[a];
        for (int step = 16; step > 0; step >>= 1)
            val += __shfl_down_sync(0xffffffff, val, step);
        if (lane == 0) sh_warp[warp][a] = val;
    }
    __syncthreads();
    if (tid < 31) {
        block_out[blockIdx.x * 31 + tid] =
            sh_warp[0][tid] + sh_warp[1][tid] + sh_warp[2][tid] + sh_warp[3][tid];
    }
}

extern "C" __global__ void smooth_depth_crop(const double *in_d, double *out_d, int h, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * w) return;
    int x = i % w, y = i / w;
    double z0 = in_d[i];
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1 || !(z0 > 0.0) || !isfinite(z0)) {
        out_d[i] = z0;
        return;
    }
    double sum = 0.0;
    int cnt = 0;
    for (int dv = -1; dv <= 1; ++dv) {
        const double *row = in_d + (y + dv) * w + x;
        for (int du = -1; du <= 1; ++du) {
            double zn = row[du];
            if (zn > 0.0 && fabs(zn - z0) < 0.006) {
                sum += zn;
                ++cnt;
            }
        }
    }
    out_d[i] = cnt > 0 ? sum / cnt : z0;
}

extern "C" __global__ void photometric_reduce(
    const double *src0, const float *ref0, int n0,
    const double *src1, const float *ref1, int n1,
    const double *src2, const float *ref2, int n2,
    const double *src3, const float *ref3, int n3,
    const float *image,
    const unsigned char *mask, const double *depth,
    int h, int w,
    int d_left, int d_top, int d_w, int d_h,
    int left, int top, int stride,
    const double *pose, const double *k, double *block_out) {
    double acc[31];
    for (int a = 0; a < 31; ++a) acc[a] = 0.0;
    int total_n = n0 + n1 + n2 + n3;
    int b1 = n0, b2 = n0 + n1, b3 = b2 + n2;
    int step_n = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_n; idx += step_n) {
        const double *sp;
        const float *ra;
        if (idx < b1) { sp = src0 + 3 * idx; ra = ref0 + 4 * idx; }
        else if (idx < b2) { int j = idx - b1; sp = src1 + 3 * j; ra = ref1 + 4 * j; }
        else if (idx < b3) { int j = idx - b2; sp = src2 + 3 * j; ra = ref2 + 4 * j; }
        else { int j = idx - b3; sp = src3 + 3 * j; ra = ref3 + 4 * j; }

        double q[3], u, v;
        project(sp, pose, k, q, u, v);
        if (!(u >= 1.0 && v >= 1.0 && u < w - 2 && v < h - 2)) continue;
        int x = (int)u, y = (int)v;
        int dx_i = x - d_left, dy_i = y - d_top;
        if (dx_i < 1 || dy_i < 1 || dx_i >= d_w - 1 || dy_i >= d_h - 1) continue;
        int dj = dy_i * d_w + dx_i;
        double z0 = depth[dj];
        if (!mask[dj] || !(z0 > 0.0) || fabs(q[2] - z0) >= 0.016) continue;
        double zr = depth[dj + 1], zl = depth[dj - 1];
        double zd = depth[dj + d_w], zu = depth[dj - d_w];
        if (!(zr > 0.0 && zl > 0.0 && zd > 0.0 && zu > 0.0)) continue;
        double dx = (zr - zl) * 0.5;
        double dy = (zd - zu) * 0.5;
        if (fabs(dx) >= 0.010 || fabs(dy) >= 0.010) continue;

        double tnx = -dx * k[0] / z0;
        double tny = -dy * k[4] / z0;
        double tnz = 1.0 + ((x - k[2]) * dx + (y - k[5]) * dy) / z0;
        double inv_tn = rsqrt(tnx * tnx + tny * tny + tnz * tnz);
        double ntx = tnx * inv_tn, nty = tny * inv_tn, ntz = tnz * inv_tn;
        if (ntz <= 0.25) continue;

        double ns0 = ra[1], ns1 = ra[2], ns2 = ra[3];
        bool has_n = (ns0 * ns0 + ns1 * ns1 + ns2 * ns2) > 0.5;
        if (has_n) {
            double nqx = pose[0] * ns0 + pose[1] * ns1 + pose[2] * ns2;
            double nqy = pose[4] * ns0 + pose[5] * ns1 + pose[6] * ns2;
            double nqz = pose[8] * ns0 + pose[9] * ns1 + pose[10] * ns2;
            if (nqx * ntx + nqy * nty + nqz * ntz <= 0.68) continue;
        }

        double ax = u - x, ay = v - y;
        int pixel = (y - top) * stride + x - left;
        double color = (1.0 - ay) * ((1.0 - ax) * image[pixel] + ax * image[pixel + 1])
                     + ay * ((1.0 - ax) * image[pixel + stride] + ax * image[pixel + stride + 1]);
        double gx = (image[pixel + 1] - image[pixel - 1]) * 0.5 * k[0] / q[2];
        double gy = (image[pixel + stride] - image[pixel - stride]) * 0.5 * k[4] / q[2];
        accumulate(acc, q, gx / 9.0, gy / 9.0, -(gx * q[0] + gy * q[1]) / (q[2] * 9.0),
                   (color - ra[0]) / 9.0, 1.0);
        acc[27] += q[0]; acc[28] += q[1]; acc[29] += q[2];
        acc[30] += 1.0;

        if (has_n) {
            double z_tgt = z0 + dx * ax + dy * ay;
            double ptx = (u - k[2]) / k[0] * z_tgt;
            double pty = (v - k[5]) / k[4] * z_tgt;
            double res_d = (ntx * (ptx - q[0]) + nty * (pty - q[1]) + ntz * (z_tgt - q[2])) / 0.003;
            accumulate(acc, q, -ntx / 0.003, -nty / 0.003, -ntz / 0.003, res_d, 1.0);
        }
    }
    reduce_block_31(acc, block_out);
}

extern "C" __global__ void edge_reduce(
    const double *src0, const unsigned char *kind0, int n0,
    const double *src1, const unsigned char *kind1, int n1,
    const double *src2, const unsigned char *kind2, int n2,
    const double *src3, const unsigned char *kind3, int n3,
    const int *grid, const float *norm, const double *depth,
    int h, int w, int source_stride,
    const double *pose, const double *k, double *block_out) {
    double acc[31];
    for (int a = 0; a < 31; ++a) acc[a] = 0.0;
    int total_n = n0 + n1 + n2 + n3;
    int b1 = n0, b2 = n0 + n1, b3 = b2 + n2;
    int step_n = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_n; idx += step_n) {
        const double *sp;
        unsigned char kv;
        if (idx < b1) { sp = src0 + source_stride * idx; kv = kind0[idx]; }
        else if (idx < b2) { int j = idx - b1; sp = src1 + source_stride * j; kv = kind1[j]; }
        else if (idx < b3) { int j = idx - b2; sp = src2 + source_stride * j; kv = kind2[j]; }
        else { int j = idx - b3; sp = src3 + source_stride * j; kv = kind3[j]; }

        double q[3], u, v;
        project(sp, pose, k, q, u, v);
        if (!(u >= -5.0 && v >= -5.0 && u < w + 5 && v < h + 5)) continue;
        int x0 = (int)floor(u), y0 = (int)floor(v), best = -1, bx = 0, by = 0;
        double best2 = 25.0;
        double ref_nx = 0.0, ref_ny = 0.0;
        if (source_stride == 6) {
            double tx = pose[0]*sp[3] + pose[1]*sp[4] + pose[2]*sp[5];
            double ty = pose[4]*sp[3] + pose[5]*sp[4] + pose[6]*sp[5];
            double tz = pose[8]*sp[3] + pose[9]*sp[4] + pose[10]*sp[5];
            double z = fmax(0.01, q[2]);
            ref_nx = (ty - q[1]*tz/z)*k[4];
            ref_ny = -(tx - q[0]*tz/z)*k[0];
            double inv = rsqrt(ref_nx*ref_nx + ref_ny*ref_ny + 1e-18);
            ref_nx *= inv;
            ref_ny *= inv;
        }
        const int *plane = grid + kv * h * w;
        for (int y = max(0, y0 - 4); y <= min(h - 1, y0 + 5); ++y)
            for (int x = max(0, x0 - 4); x <= min(w - 1, x0 + 5); ++x) {
                int j = plane[y * w + x];
                if (j < 0) continue;
                if (source_stride == 6 &&
                    ref_nx*norm[2*j] + ref_ny*norm[2*j + 1] < 0.7071) continue;
                double d = (u - x) * (u - x) + (v - y) * (v - y);
                if (d < best2) { best2 = d; best = j; bx = x; by = y; }
            }
        if (best < 0 || fabs(depth[best] - q[2]) >= 0.015) continue;
        double nx = norm[2 * best], ny = norm[2 * best + 1];
        double gx = nx * k[0] / q[2], gy = ny * k[4] / q[2];
        accumulate(acc, q, gx, gy, -(gx * q[0] + gy * q[1]) / q[2],
                   nx * (u - bx) + ny * (v - by), 1.5);
        accumulate(acc, q, 0.0, 0.0, 250.0, (q[2] - depth[best]) * 250.0, 1.0);
        acc[27] += q[0]; acc[28] += q[1]; acc[29] += q[2];
        acc[30] += 1.0;
    }
    reduce_block_31(acc, block_out);
}

extern "C" __global__ void eval_poses_rgb(
    const float* pts, const float* rgb_ref, int n,
    const float* poses, int m,
    const unsigned short* low_mm, const unsigned short* depth_mm,
    const unsigned char* mask, const unsigned char* dil_mask, const unsigned char* rgb_img,
    int w, int h, float fx, float fy, float cx, float cy,
    float* out_stats)
{
    int pid = blockIdx.y;
    int tid = threadIdx.x;
    if (pid >= m) return;
    const float* p = poses + 16 * pid;

    float sum_dl = 0.f, cnt_dl = 0.f;
    for (int j = tid; j < n; j += blockDim.x) {
        const float* a = pts + 3 * j;
        float z = p[8]*a[0] + p[9]*a[1] + p[10]*a[2] + p[11];
        if (z <= 0.05f) continue;
        float x = p[0]*a[0] + p[1]*a[1] + p[2]*a[2] + p[3];
        float y = p[4]*a[0] + p[5]*a[1] + p[6]*a[2] + p[7];
        int u = __float2int_rn(fx * x / z + cx);
        int v = __float2int_rn(fy * y / z + cy);
        if (u < 0 || u >= w || v < 0 || v >= h) continue;
        int idx = v * w + u;
        if (mask[idx] && depth_mm[idx] > 0 && fabsf(depth_mm[idx] * 0.001f - z) < 0.014f) {
            const float* rr = rgb_ref + 3 * j;
            const unsigned char* ro = rgb_img + 3 * idx;
            float ly_r = (rr[0] + rr[1] + rr[2]) * (1.f / 3.f);
            float ly_o = ((float)ro[0] + (float)ro[1] + (float)ro[2]) * (1.f / 3.f);
            sum_dl += (ly_o - ly_r);
            cnt_dl += 1.f;
        }
    }
    __shared__ float sh_sum[4], sh_cnt[4];
    int lane = tid & 31, warp = tid >> 5;
    for (int step = 16; step > 0; step >>= 1) {
        sum_dl += __shfl_down_sync(0xffffffff, sum_dl, step);
        cnt_dl += __shfl_down_sync(0xffffffff, cnt_dl, step);
    }
    if (lane == 0) { sh_sum[warp] = sum_dl; sh_cnt[warp] = cnt_dl; }
    __syncthreads();
    float tot_cnt = sh_cnt[0] + sh_cnt[1] + sh_cnt[2] + sh_cnt[3];
    float shift_l = tot_cnt >= 8.f ? (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]) / tot_cnt : 0.f;
    shift_l = fminf(24.f, fmaxf(-24.f, shift_l));

    float acc[10];
    for (int k = 0; k < 10; ++k) acc[k] = 0.f;

    for (int j = tid; j < n; j += blockDim.x) {
        const float* a = pts + 3 * j;
        float z = p[8]*a[0] + p[9]*a[1] + p[10]*a[2] + p[11];
        if (z <= 0.05f) continue;
        float x = p[0]*a[0] + p[1]*a[1] + p[2]*a[2] + p[3];
        float y = p[4]*a[0] + p[5]*a[1] + p[6]*a[2] + p[7];
        int u = __float2int_rn(fx * x / z + cx);
        int v = __float2int_rn(fy * y / z + cy);
        if (u < 0 || u >= w || v < 0 || v >= h) continue;
        int idx = v * w + u;
        unsigned short lmm = low_mm[idx];
        if (lmm > 0) {
            acc[0] += 1.f;
            float free_m = lmm * 0.001f - z - 0.012f;
            if (free_m > 0.f) {
                acc[1] += 1.f;
                if (!dil_mask[idx]) acc[2] += 1.f;
            }
        }
        if (mask[idx] && depth_mm[idx] > 0 && fabsf(depth_mm[idx] * 0.001f - z) < 0.013f) {
            acc[3] += 1.f;
            const float* rr = rgb_ref + 3 * j;
            const unsigned char* ro = rgb_img + 3 * idx;
            float dr = fabsf(((float)ro[0] - shift_l) - rr[0]);
            float dg = fabsf(((float)ro[1] - shift_l) - rr[1]);
            float db = fabsf(((float)ro[2] - shift_l) - rr[2]);
            float max_c = fmaxf(dr, fmaxf(dg, db));
            if (max_c < 32.f) acc[4] += 1.f;
            float yr = 0.299f * rr[0] + 0.587f * rr[1] + 0.114f * rr[2];
            float yo = 0.299f * ro[0] + 0.587f * ro[1] + 0.114f * ro[2];
            acc[5] += yr;
            acc[6] += yo;
            acc[7] += yr * yr;
            acc[8] += yo * yo;
            acc[9] += yr * yo;
        }
    }
    __shared__ float sh_out[4][10];
    for (int c = 0; c < 10; ++c) {
        float val = acc[c];
        for (int step = 16; step > 0; step >>= 1) val += __shfl_down_sync(0xffffffff, val, step);
        if (lane == 0) sh_out[warp][c] = val;
    }
    __syncthreads();
    if (tid < 10) {
        out_stats[pid * 10 + tid] = sh_out[0][tid] + sh_out[1][tid] + sh_out[2][tid] + sh_out[3][tid];
    }
}
"""


def cuda_available():
    try:
        import cupy as cp
    except ImportError:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError as error:
        # A CPU installation may have CuPy installed without an NVIDIA driver.
        if error.status in (35, 100):
            return False
        raise


class CudaRegistration:
    _MAX_CACHED_ARRAYS = 20
    _MAX_BLOCKS = 64
    _MODULE_CACHE: dict[int, object] = {}

    def __init__(self):
        try:
            import cupy as cp
        except ImportError as error:
            raise RuntimeError(
                "CUDA registration requires CuPy for the installed CUDA toolkit"
            ) from error
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("CUDA registration requires a visible GPU")
        self.cp = cp
        self.device = cp.cuda.Device()
        dev_id = int(self.device.id)
        with self.device:
            module = self._MODULE_CACHE.get(dev_id)
            if module is None:
                module = cp.RawModule(code=_SOURCE, options=("--std=c++11",))
                self._MODULE_CACHE[dev_id] = module
            self.module = module
        self.pool = cp.cuda.MemoryPool()
        self.full_depth = None
        self.sparse_region = None
        self._array_cache: OrderedDict[tuple[int, object], tuple[np.ndarray, object]] = OrderedDict()
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            # Preallocate tiny permanent buffers so the CUDA context is active
            # even on empty-mask frames and per-iteration allocations are avoided.
            self._empty_f64 = self.cp.zeros(1, dtype=self.cp.float64)
            self._empty_f32 = self.cp.zeros(4, dtype=self.cp.float32)
            self._empty_u8 = self.cp.zeros(1, dtype=self.cp.uint8)
            self._pose_buf = self.cp.empty((4, 4), dtype=self.cp.float64)
            self._k_buf = self.cp.empty((3, 3), dtype=self.cp.float64)
            self._block_buf = self.cp.empty((self._MAX_BLOCKS, 31), dtype=self.cp.float64)
        self._upper = np.triu_indices(6)
        self.sparse_kernel = self.module.get_function("sparse_surface_depth")
        self.dilate = self.module.get_function("dilate_mask")
        self.condition = self.module.get_function("condition_depth")
        self.condition_u16 = self.module.get_function("condition_depth_u16")
        self.smooth_depth = self.module.get_function("smooth_depth_crop")
        self.photo_kernel = self.module.get_function("photometric_reduce")
        self.edge_kernel = self.module.get_function("edge_reduce")
        self.distances = self.module.get_function("descriptor_distances")
        self.ratio = self.module.get_function("descriptor_ratio")
        self.eval_rgb_kernel = self.module.get_function("eval_poses_rgb")
        self.calls = {
            "descriptor_pairs": 0,
            "depth_conditioning": 0,
            "photometric": 0,
            "edge_alignment": 0,
        }

    def _upload_cached(self, array, dtype):
        """Cache device copies only for read-only keyframe buffers."""
        if isinstance(array, np.ndarray) and not array.flags.writeable:
            key = (id(array), dtype)
            cached = self._array_cache.get(key)
            if cached is not None and cached[0] is array:
                self._array_cache.move_to_end(key)
                return cached[1]
            device_arr = self.cp.asarray(np.ascontiguousarray(array, dtype=dtype))
            self._array_cache[key] = (array, device_arr)
            if len(self._array_cache) > self._MAX_CACHED_ARRAYS:
                self._array_cache.popitem(last=False)
            return device_arr
        return self.cp.asarray(np.ascontiguousarray(array, dtype=dtype))

    def store_descriptors(self, descriptor):
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            return self.cp.asarray(descriptor, dtype=self.cp.float32, order="C")

    def match_descriptors(self, a, b):
        n, dim = a.shape
        m = len(b)
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            distances = self.cp.empty((n, m), self.cp.float32)
            chosen = self.cp.empty(n, self.cp.int32)
            dims = np.int32(n), np.int32(m)
            self.distances(
                ((n * m + 3) // 4,), (128,), (a, b, *dims, np.int32(dim), distances)
            )
            self.ratio(((n + 127) // 128,), (128,), (distances, *dims, chosen))
            target = chosen.get()
            self.calls["descriptor_pairs"] += 1
            source = np.flatnonzero(target >= 0)
            return source, target[source]

    def prepare_depth(self, mask, depth_mm):
        cp = self.cp
        self.full_depth = None
        self.sparse_region = None
        host_mask = np.ascontiguousarray(mask, np.uint8)
        height_full, width_full = host_mask.shape
        x, y, width, height = cv2.boundingRect(host_mask)
        if not width:
            out_mask = np.zeros(host_mask.shape, dtype=np.uint8)
            out_depth = np.multiply(depth_mm, 0.001, dtype=np.float64)
            self.calls["depth_conditioning"] += 1
            return out_mask, out_depth
        # Mirror the CPU 8-pixel halo around the observed mask so sensor borders
        # are preserved while unmasked regions stay off the GPU.
        top = max(0, y - 8)
        bottom = min(height_full, y + height + 8)
        left = max(0, x - 8)
        right = min(width_full, x + width + 8)
        crop_h, crop_w = bottom - top, right - left
        with self.device, cp.cuda.using_allocator(self.pool.malloc):
            raw_crop = cp.asarray(np.ascontiguousarray(host_mask[top:bottom, left:right]))
            native_mm = depth_mm.dtype == np.uint16
            mm_crop = cp.asarray(
                np.ascontiguousarray(
                    depth_mm[top:bottom, left:right],
                    dtype=np.uint16 if native_mm else np.float64,
                )
            )
            condition = self.condition_u16 if native_mm else self.condition
            dilated = cp.empty_like(raw_crop)
            support = cp.empty_like(raw_crop)
            corrected = cp.empty((crop_h, crop_w), dtype=cp.float64)
            bounds = tuple(
                map(
                    np.int32,
                    (
                        x - left - 3,
                        y - top - 3,
                        x - left + width + 3,
                        y - top + height + 3,
                    ),
                )
            )
            dims = (np.int32(crop_h), np.int32(crop_w))
            blocks = ((crop_h * crop_w + 127) // 128,)
            self.dilate(blocks, (128,), (raw_crop, dilated, *dims, *bounds))
            condition(blocks, (128,), (raw_crop, dilated, mm_crop, support, corrected, *dims))
            if top == 0 and bottom == height_full and left == 0 and right == width_full:
                out_mask, out_depth = support.get(), corrected.get()
            else:
                out_mask = np.zeros(host_mask.shape, dtype=np.uint8)
                out_depth = np.empty(host_mask.shape, dtype=np.float64)
                if top > 0:
                    np.multiply(depth_mm[:top], 0.001, dtype=np.float64, out=out_depth[:top])
                if bottom < height_full:
                    np.multiply(depth_mm[bottom:], 0.001, dtype=np.float64, out=out_depth[bottom:])
                if left > 0:
                    np.multiply(
                        depth_mm[top:bottom, :left],
                        0.001,
                        dtype=np.float64,
                        out=out_depth[top:bottom, :left],
                    )
                if right < width_full:
                    np.multiply(
                        depth_mm[top:bottom, right:],
                        0.001,
                        dtype=np.float64,
                        out=out_depth[top:bottom, right:],
                    )
                out_mask[top:bottom, left:right] = support.get()
                out_depth[top:bottom, left:right] = corrected.get()

            self.full_depth = (
                out_mask,
                out_depth,
                left,
                top,
                crop_w,
                crop_h,
                support,
                corrected,
            )
            self.calls["depth_conditioning"] += 1
            return out_mask, out_depth

    def sample_depth(self, depth, mask, x, y):
        if not len(x):
            return depth[y, x]
        if (
            self.full_depth is None
            or self.full_depth[0] is not mask
            or self.full_depth[1] is not depth
        ):
            from ._multiview_registration import surface_depth

            return surface_depth(depth, mask, x, y)
        if self.sparse_region is None:
            bx, by, bw, bh = cv2.boundingRect(mask)
            if not bw:
                return depth[y, x]
            _, _, d_left, d_top, d_w, d_h, d_mask, d_depth = self.full_depth
            with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
                out = self.cp.empty((bh, bw), dtype=self.cp.float64)
                dims = tuple(
                    map(
                        np.int32,
                        (*mask.shape, d_left, d_top, d_w, d_h, bx, by, bw, bh),
                    )
                )
                self.sparse_kernel(
                    ((out.size + 127) // 128,),
                    (128,),
                    (d_mask, d_depth, *dims, out),
                )
                self.sparse_region = bx, by, out.get()
        bx, by, region = self.sparse_region
        bh, bw = region.shape
        inside = (x >= bx) & (x < bx + bw) & (y >= by) & (y < by + bh)
        if np.all(inside):
            return region[y - by, x - bx]
        out = depth[y, x].copy()
        out[inside] = region[y[inside] - by, x[inside] - bx]
        return out

    def _pack_slots(self, pairs, aux_dtype, empty_aux):
        if len(pairs) > 4:
            src_all, aux_all = (np.concatenate(v) for v in zip(*pairs))
            pairs = [(src_all, aux_all)]
        slots = []
        total = 0
        for src, aux in pairs:
            n = int(len(src))
            if n == 0:
                continue
            slots.append(
                (
                    self._upload_cached(src, np.float64),
                    self._upload_cached(aux, aux_dtype),
                    np.int32(n),
                )
            )
            total += n
        while len(slots) < 4:
            slots.append((self._empty_f64, empty_aux, np.int32(0)))
        flat = []
        for s, a, n in slots:
            flat.extend((s, a, n))
        return tuple(flat), total

    def _iterate(self, kernel, name, args, total_n, pose, k, *, edge, sparse=None):
        num_blocks = min(self._MAX_BLOCKS, (total_n + 127) // 128)
        self._k_buf.set(np.ascontiguousarray(k, dtype=np.float64))
        upper = self._upper
        upper_t = (upper[1], upper[0])
        block_view = self._block_buf[:num_blocks]
        sparse_weight = SPARSE_EDGE_WEIGHT if edge else SPARSE_DIRECT_WEIGHT
        for _ in range(4 if edge else 5):
            self._pose_buf.set(np.ascontiguousarray(pose, dtype=np.float64))
            kernel(
                (num_blocks,),
                (128,),
                (*args, self._pose_buf, self._k_buf, self._block_buf),
            )
            self.calls[name] += 1
            # Copy only one compact 31-double row per block (at most 15 KiB).
            total = block_view.get().sum(axis=0)
            count = total[30]
            if count < (40 if edge else 30):
                break
            center = total[27:30] / count
            x, y, z = center
            shift = np.eye(6)
            shift[3:, :3] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
            normal = np.empty((6, 6))
            normal[upper] = total[:21]
            normal[upper_t] = total[:21]
            lhs = shift.T @ normal @ shift
            rhs = shift.T @ total[21:27]
            sparse_terms = sparse_normal_terms(sparse, pose, center, sparse_weight)
            if sparse_terms is not None:
                s_jac, s_res = sparse_terms
                lhs = lhs + s_jac.T @ s_jac
                rhs = rhs - s_jac.T @ s_res
            step = np.linalg.lstsq(lhs, rhs, rcond=1e-12 if edge else 1e-16)[0]
            angle, translation = np.linalg.norm(step[:3]), np.linalg.norm(step[3:])
            if angle > (0.07 if edge else 0.12) or translation > (
                0.005 if edge else 0.012
            ):
                break
            rot = cv2.Rodrigues(step[:3])[0]
            delta = np.eye(4)
            delta[:3, :3], delta[:3, 3] = rot, center + step[3:] - rot @ center
            pose = delta @ pose
            if not edge and angle < 0.0005 and translation < 0.0001:
                break
        return pose

    def direct(self, pose, views, gray, mask, depth, k, sparse=None):
        if not views:
            return pose
        x, y, width, height = cv2.boundingRect(np.ascontiguousarray(mask, np.uint8))
        if not width:
            return pose
        h_full, w_full = gray.shape
        # Include the one-pixel derivative stencil and the one-pixel blur
        # footprint. Keep coordinates in the original calibration.
        top, left = max(0, y - 2), max(0, x - 2)
        bottom, right = min(h_full, y + height + 2), min(w_full, x + width + 2)
        region = gray[top:bottom, left:right]
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            slot_args, total_n = self._pack_slots(views, np.float32, self._empty_f32)
            if total_n < 30:
                return pose
            arr = self.cp.asarray
            if (
                self.full_depth is not None
                and mask is self.full_depth[0]
                and depth is self.full_depth[1]
            ):
                d_left, d_top, d_w, d_h, device_mask, raw_device_depth = self.full_depth[2:]
            else:
                d_top, d_left = max(0, y - 4), max(0, x - 4)
                d_bottom = min(h_full, y + height + 4)
                d_right = min(w_full, x + width + 4)
                d_w, d_h = d_right - d_left, d_bottom - d_top
                device_mask = arr(
                    np.ascontiguousarray(mask[d_top:d_bottom, d_left:d_right], np.uint8)
                )
                raw_device_depth = arr(
                    np.ascontiguousarray(
                        depth[d_top:d_bottom, d_left:d_right], np.float64
                    )
                )
            device_depth = self.cp.empty((d_h, d_w), dtype=self.cp.float64)
            self.smooth_depth(
                ((d_h * d_w + 127) // 128,),
                (128,),
                (raw_device_depth, device_depth, np.int32(d_h), np.int32(d_w)),
            )
            args = (
                *slot_args,
                arr(appearance(region)),
                device_mask,
                device_depth,
                np.int32(h_full),
                np.int32(w_full),
                np.int32(d_left),
                np.int32(d_top),
                np.int32(d_w),
                np.int32(d_h),
                np.int32(left),
                np.int32(top),
                np.int32(region.shape[1]),
            )
            return self._iterate(
                self.photo_kernel,
                "photometric",
                args,
                total_n,
                pose,
                k,
                edge=False,
                sparse=sparse,
            )

    def edges(self, pose, sources, measurement, k, sparse=None):
        uv, norm, points, inside = measurement
        if len(uv) < 24 or not sources:
            return pose
        width, height = int(uv[:, 0].max()) + 1, int(uv[:, 1].max()) + 1
        grid = np.full((2, height, width), -1, np.int32)
        for value in (False, True):
            idx = np.flatnonzero(inside == value)
            if len(idx) > 3:
                gx, gy = uv[idx].T
                grid[int(value), gy, gx] = idx
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            slot_args, total_n = self._pack_slots(sources, np.uint8, self._empty_u8)
            if total_n < 24:
                return pose
            arr = self.cp.asarray
            args = (
                *slot_args,
                arr(grid),
                arr(np.ascontiguousarray(norm, np.float32)),
                arr(np.ascontiguousarray(points[:, 2], np.float64)),
                np.int32(height),
                np.int32(width),
                np.int32(sources[0][0].shape[1]),
            )
            return self._iterate(
                self.edge_kernel,
                "edge_alignment",
                args,
                total_n,
                pose,
                k,
                edge=True,
                sparse=sparse,
            )

    def prepare_verify_frame(self, rgb, mask_u8, clean_depth_mm, raw_depth_mm, k):
        raw_u16 = (
            np.ascontiguousarray(raw_depth_mm)
            if raw_depth_mm.dtype == np.uint16
            else np.clip(np.rint(raw_depth_mm), 0, 65535).astype(np.uint16)
        )
        clean_u16 = (
            np.ascontiguousarray(clean_depth_mm)
            if clean_depth_mm.dtype == np.uint16
            else np.clip(np.rint(clean_depth_mm), 0, 65535).astype(np.uint16)
        )
        low = cv2.erode(raw_u16, np.ones((5, 5), np.uint8))
        dil = cv2.dilate(mask_u8, np.ones((9, 9), np.uint8))
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            return (
                self.cp.asarray(low),
                self.cp.asarray(clean_u16),
                self.cp.asarray(np.ascontiguousarray(mask_u8, np.uint8)),
                self.cp.asarray(dil),
                self.cp.asarray(np.ascontiguousarray(rgb, np.uint8)),
                k,
            )

    def eval_poses_rgb(self, pts, rgb_ref, poses, frame_gpu):
        n = int(len(pts))
        m = int(len(poses))
        if n == 0 or m == 0:
            return np.zeros((m, 10), np.float32)
        low_mm, depth_mm, mask_u8, dil_u8, rgb_u8, k = frame_gpu
        h, w = depth_mm.shape
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            d_pts = self.cp.asarray(np.ascontiguousarray(pts, dtype=np.float32))
            d_rgb = self.cp.asarray(np.ascontiguousarray(rgb_ref, dtype=np.float32))
            d_poses = self.cp.asarray(np.ascontiguousarray(poses, dtype=np.float32))
            out = self.cp.empty((m, 10), dtype=self.cp.float32)
            self.eval_rgb_kernel(
                (1, m),
                (128,),
                (
                    d_pts,
                    d_rgb,
                    np.int32(n),
                    d_poses,
                    np.int32(m),
                    low_mm,
                    depth_mm,
                    mask_u8,
                    dil_u8,
                    rgb_u8,
                    np.int32(w),
                    np.int32(h),
                    np.float32(k[0, 0]),
                    np.float32(k[1, 1]),
                    np.float32(k[0, 2]),
                    np.float32(k[1, 2]),
                    out,
                ),
            )
            return out.get()

    def close(self):
        self.full_depth = None
        self.sparse_region = None
        self._array_cache.clear()
        self._empty_f64 = None
        self._empty_f32 = None
        self._empty_u8 = None
        self._pose_buf = None
        self._k_buf = None
        self._block_buf = None
        if self.pool is not None:
            with self.device:
                self.pool.free_all_blocks()
                self.cp.get_default_memory_pool().free_all_blocks()
