"""CUDA linearization for metric RGB-D alignment and depth-backed edge registration.

Each thread contributes two robust residuals. Device reduction returns a packed
6x6 normal system and centroid; the host performs the small rigid-pose solve.
"""

import cv2
import numpy as np

from ._multiview_registration import appearance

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
    const unsigned char *mask, const double *z, int h, int w,
    int top, int left, int rows, int cols, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows*cols) return;
    int x = left + i%cols, y = top + i/cols;
    const int dx[4] = {1,0,1,1}, dy[4] = {0,1,1,-1};
    double center = z[y*w+x], values[5] = {center,center,center,center,center};
    for (int d=0; d<4; ++d) {
        int x0=x-dx[d], x1=x+dx[d], y0=y-dy[d], y1=y+dy[d];
        if (x0<0 || x1>=w || y0<0 || y1<0 || y0>=h || y1>=h) continue;
        int j=y0*w+x0, k=y1*w+x1;
        double a=z[j], b=z[k];
        if (mask[j] && mask[k] && center>0 && a>0 && b>0 &&
            fabs(a-center)<.009 && fabs(b-center)<.009)
            values[d+1] = 2*a*b/fmax(a+b,1e-12);
    }
    for (int j=1; j<5; ++j) {
        double v=values[j]; int k=j;
        while (k>0 && v<values[k-1]) {values[k]=values[k-1]; --k;}
        values[k]=v;
    }
    out[i]=values[2];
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

extern "C" __global__ void photometric(
    const double *src,const float *ref,int n,const float *image,
    const unsigned char *mask,const double *depth,int h,int w,
    int left,int top,int stride,const double *pose,const double *k,double *rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double *out=rows+31*i;
    for(int a=0;a<31;++a) out[a]=0;
    double q[3],u,v;
    project(src+3*i,pose,k,q,u,v);
    if(!(u>=1 && v>=1 && u<w-2 && v<h-2)) return;
    int x=(int)u,y=(int)v,j=y*w+x;
    if(!mask[j] || fabs(q[2]-depth[j])>=0.016) return;
    double dx=(depth[j+1]-depth[j-1])*0.5,dy=(depth[j+w]-depth[j-w])*0.5;
    if(fabs(dx)>=0.01 || fabs(dy)>=0.01) return;
    double ax=u-x,ay=v-y;
    int pixel=(y-top)*stride+x-left;
    double color=(1-ay)*((1-ax)*image[pixel]+ax*image[pixel+1])
                +ay*((1-ax)*image[pixel+stride]+ax*image[pixel+stride+1]);
    double gx=(image[pixel+1]-image[pixel-1])*0.5*k[0]/q[2];
    double gy=(image[pixel+stride]-image[pixel-stride])*0.5*k[4]/q[2];
    accumulate(out,q,gx/9,gy/9,-(gx*q[0]+gy*q[1])/(q[2]*9),(color-ref[i])/9,1);
    gx=dx*k[0]/q[2];gy=dy*k[4]/q[2];
    accumulate(out,q,gx/.003,gy/.003,(-(gx*q[0]+gy*q[1])/q[2]-1)/.003,
               (depth[j]+dx*ax+dy*ay-q[2])/.003,1);
    for(int a=0;a<3;++a) out[27+a]=q[a];
    out[30]=1;
}

extern "C" __global__ void edge_alignment(
    const double *src,const unsigned char *kind,int n,const int *grid,
    const float *norm,const double *depth,int h,int w,const double *pose,
    const double *k,double *rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double *out=rows+31*i;
    for(int a=0;a<31;++a) out[a]=0;
    double q[3],u,v;
    project(src+3*i,pose,k,q,u,v);
    if(!(u>=-5 && v>=-5 && u<w+5 && v<h+5)) return;
    int x0=(int)floor(u),y0=(int)floor(v),best=-1,bx=0,by=0;
    double best2=25.;
    // Search every pixel within the CPU correspondence gate. The grid contains
    // only observed edges and keeps silhouettes separate from interior edges.
    grid+=kind[i]*h*w;
    for(int y=max(0,y0-4);y<=min(h-1,y0+5);++y)
        for(int x=max(0,x0-4);x<=min(w-1,x0+5);++x) {
            int j=grid[y*w+x];
            if(j<0) continue;
            double d=(u-x)*(u-x)+(v-y)*(v-y);
            if(d<best2) {best2=d; best=j; bx=x; by=y;}
        }
    if(best<0 || fabs(depth[best]-q[2])>=.015) return;
    double nx=norm[2*best],ny=norm[2*best+1];
    double gx=nx*k[0]/q[2],gy=ny*k[4]/q[2];
    accumulate(out,q,gx,gy,-(gx*q[0]+gy*q[1])/q[2],nx*(u-bx)+ny*(v-by),1.5);
    accumulate(out,q,0,0,250,(q[2]-depth[best])*250,1);
    for(int a=0;a<3;++a) out[27+a]=q[a];
    out[30]=1;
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
        self.module = cp.RawModule(code=_SOURCE, options=("--std=c++11",))
        self.pool = cp.cuda.MemoryPool()
        self.full_depth = None
        self.sparse_kernel = self.module.get_function("sparse_surface_depth")
        self.sparse_region = None
        self.dilate = self.module.get_function("dilate_mask")
        self.condition = self.module.get_function("condition_depth")
        self.condition_u16 = self.module.get_function("condition_depth_u16")
        self.photo_kernel = self.module.get_function("photometric")
        self.edge_kernel = self.module.get_function("edge_alignment")
        self.distances = self.module.get_function("descriptor_distances")
        self.ratio = self.module.get_function("descriptor_ratio")
        self.calls = {
            "descriptor_pairs": 0,
            "depth_conditioning": 0,
            "photometric": 0,
            "edge_alignment": 0,
        }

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
        with self.device, cp.cuda.using_allocator(self.pool.malloc):
            host_mask = np.ascontiguousarray(mask, np.uint8)
            x, y, width, height = cv2.boundingRect(host_mask)
            bounds = tuple(map(np.int32, (x - 3, y - 3, x + width + 3, y + height + 3)))
            raw = cp.asarray(host_mask)
            native_mm = depth_mm.dtype == np.uint16
            mm = cp.asarray(
                depth_mm, dtype=cp.uint16 if native_mm else cp.float64, order="C"
            )
            condition = self.condition_u16 if native_mm else self.condition
            dilated, support = cp.empty_like(raw), cp.empty_like(raw)
            corrected = cp.empty(mm.shape, dtype=cp.float64)
            dims = tuple(map(np.int32, mask.shape))
            blocks = ((mask.size + 127) // 128,)
            self.dilate(blocks, (128,), (raw, dilated, *dims, *bounds))
            condition(blocks, (128,), (raw, dilated, mm, support, corrected, *dims))
            # Outside the dilated mask rows the kernel returns zero support and
            # the original millimeter depth converted to meters.
            start = max(0, y - 3)
            stop = min(mask.shape[0], y + height + 3) if height else 0
            if start == 0 and stop == mask.shape[0]:
                host_mask, host_depth = support.get(), corrected.get()
            else:
                host_mask = np.zeros(mask.shape, dtype=np.uint8)
                host_depth = np.empty(mask.shape, dtype=np.float64)
                for region in (slice(0, start), slice(stop, None)):
                    np.multiply(depth_mm[region], 0.001, dtype=np.float64, out=host_depth[region])
                if stop > start:
                    region = slice(start, stop)
                    support[region].get(out=host_mask[region])
                    corrected[region].get(out=host_depth[region])

            self.full_depth = host_mask, host_depth, support, corrected
            self.calls["depth_conditioning"] += 1
            return host_mask, host_depth

    def sample_depth(self, depth, mask, x, y):
        if not len(x):
            return depth[y, x]
        if self.full_depth is None or self.full_depth[0] is not mask or self.full_depth[1] is not depth:
            from ._multiview_registration import surface_depth
            return surface_depth(depth, mask, x, y)
        if self.sparse_region is None:
            left, top, width, height = cv2.boundingRect(mask)
            if not width:
                return depth[y, x]
            with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
                out = self.cp.empty((height, width), dtype=self.cp.float64)
                dims = tuple(map(np.int32, (*mask.shape, top, left, height, width)))
                self.sparse_kernel(((out.size+127)//128,), (128,), (*self.full_depth[2:], *dims, out))
                self.sparse_region = left, top, out.get()
        left, top, region = self.sparse_region
        return region[y-top, x-left]

    def _iterate(self, kernel, name, inputs, n, pose, k, *, edge):
        cp = self.cp
        device_k = cp.asarray(np.ascontiguousarray(k, dtype=np.float64))
        capacity = min(n, 8192)
        rows = cp.empty((capacity, 31), dtype=cp.float64)
        upper = np.triu_indices(6)
        for _ in range(4 if edge else 5):
            device_pose = cp.asarray(np.ascontiguousarray(pose, dtype=np.float64))
            summed = None
            for start in range(0, n, capacity):
                count = min(capacity, n - start)
                packet = (
                    inputs[0][start:],
                    inputs[1][start:],
                    np.int32(count),
                    *inputs[3:],
                )
                kernel(
                    ((count + 127) // 128,),
                    (128,),
                    (*packet, device_pose, device_k, rows),
                )
                self.calls[name] += 1
                partial = cp.sum(rows[:count], axis=0)
                summed = partial if summed is None else summed + partial
            # get() waits for the current stream, including reduction and transfer.
            total = summed.get()
            count = total[30]
            if count < (40 if edge else 30):
                break
            center = total[27:30] / count
            x, y, z = center
            shift = np.eye(6)
            shift[3:, :3] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
            normal = np.empty((6, 6))
            normal[upper] = total[:21]
            normal[(upper[1], upper[0])] = total[:21]
            lhs = shift.T @ normal @ shift
            rhs = shift.T @ total[21:27]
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

    def direct(self, pose, views, gray, mask, depth, k):
        if not views:
            return pose
        src, colors = (np.concatenate(v) for v in zip(*views))
        if len(src) < 30:
            return pose
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            arr = self.cp.asarray
            if (
                self.full_depth is not None
                and mask is self.full_depth[0]
                and depth is self.full_depth[1]
            ):
                device_mask, device_depth = self.full_depth[2:]
            else:
                device_mask = arr(np.ascontiguousarray(mask, np.uint8))
                device_depth = arr(np.ascontiguousarray(depth, np.float64))
            # Include the one-pixel derivative stencil and the one-pixel blur
            # footprint. Keep coordinates in the original calibration.
            x, y, width, height = cv2.boundingRect(np.ascontiguousarray(mask, np.uint8))
            if not width:
                return pose
            top, left = max(0, y - 2), max(0, x - 2)
            region = gray[top:y + height + 2, left:x + width + 2]
            args = (
                arr(np.ascontiguousarray(src, np.float64)),
                arr(colors, dtype=np.float32),
                np.int32(len(src)),
                arr(appearance(region)),
                device_mask,
                device_depth,
                *map(np.int32, gray.shape),
                np.int32(left), np.int32(top), np.int32(region.shape[1]),
            )
            return self._iterate(
                self.photo_kernel, "photometric", args, len(src), pose, k, edge=False
            )

    def edges(self, pose, sources, measurement, k):
        uv, norm, points, inside = measurement
        if len(uv) < 24 or not sources:
            return pose
        src, kind = map(np.concatenate, zip(*sources))
        if len(src) < 24:
            return pose
        width, height = uv.max(axis=0) + 1
        grid = np.full((2, height, width), -1, np.int32)
        for value in (False, True):
            idx = np.flatnonzero(inside == value)
            if len(idx) > 3:
                x, y = uv[idx].T
                grid[int(value), y, x] = idx
        with self.device, self.cp.cuda.using_allocator(self.pool.malloc):
            arr = self.cp.asarray
            args = (
                arr(np.ascontiguousarray(src, np.float64)),
                arr(kind, dtype=np.uint8),
                np.int32(len(src)),
                arr(grid),
                arr(np.ascontiguousarray(norm, np.float32)),
                arr(np.ascontiguousarray(points[:, 2], np.float64)),
                np.int32(height),
                np.int32(width),
            )
            return self._iterate(
                self.edge_kernel, "edge_alignment", args, len(src), pose, k, edge=True
            )
