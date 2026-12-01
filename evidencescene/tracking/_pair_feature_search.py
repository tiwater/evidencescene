"""Find the same three eligible surface-pair neighbors within the original descriptor radius."""
import cupy as cp
import numpy as np
from scipy.spatial import cKDTree


# One warp evaluates a descriptor. Sorted point-pair lengths exclude all
# source descriptors that cannot pass the five-dimensional distance bound.
_NEIGHBORS = cp.RawKernel(r"""
extern "C" __global__ void neighbors(const double* src, const long long* ids, int n,
                                     const double* queries, int m, double radius,
                                     long long* matches, unsigned char* ambiguous) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= m) return;
    const double* q = queries + 5*row;
    const double bound = radius + 1.e-12;
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (src[5*mid] < q[0] - bound) lo = mid + 1; else hi = mid;
    }
    const double infinity = __longlong_as_double(0x7ff0000000000000LL);
    double d[4] = {infinity, infinity, infinity, infinity};
    int idx[4] = {-1,-1,-1,-1};
    for (int i = lo + lane; i < n; i += 32) {
        const double* p = src + 5*i;
        if (p[0] > q[0] + bound) break;
        double v = 0.;
        for (int k=0;k<5;++k) { double delta = q[k] - p[k]; v += delta * delta; }
        if (v > bound * bound || v > d[3]) continue;
        int source = ids[i];
        for (int k=0;k<4;++k) {
            if (v < d[k] || (v == d[k] && source < idx[k])) {
                double old = d[k]; d[k] = v; v = old;
                int orig = idx[k]; idx[k] = source; source = orig;
            }
        }
    }
    // Merging the four nearest per lane gives the global four. The fourth
    // detects ties at the third-place cutoff as well as inside the top three.
    double previous = -1.; int used = 0; bool tie = false;
    for (int rank=0;rank<4;++rank) {
        double nearest = d[used < 4 ? used : 3];
        if (used == 4) nearest = infinity;
        for (int off=16;off;off/=2)
            nearest = fmin(nearest, __shfl_xor_sync(0xffffffff, nearest, off));
        int winner = __ffs(__ballot_sync(0xffffffff, used < 4 && d[used] == nearest))-1;
        if (!isfinite(nearest)) break;
        int chosen = __shfl_sync(0xffffffff, idx[used < 4 ? used : 3], winner);
        if (rank && nearest - previous < 1.e-12) tie = true;
        if (fabs(nearest-radius*radius)<1.e-12) tie = true;
        if (!lane && rank<3 && nearest < radius*radius) matches[row*3+rank] = chosen;
        previous = nearest;
        if (lane == winner) ++used;
    }
    if (!lane) ambiguous[row] = tie;
}
""", "neighbors", options=("--fmad=false",))


class PairFeatureSearch:
    def __init__(self, features):
        self.features = features
        order = np.argsort(features[:, 0], kind="stable")
        self.sorted = cp.asarray(features[order], dtype=cp.float64, order="C")
        self.indices = cp.asarray(order, dtype=cp.int64)
        self.cpu_tree = None

    def query(self, queries, radius):
        if len(queries) == 0:
            return np.empty((0, 3), dtype=np.int64)
        q = cp.asarray(queries, dtype=cp.float64, order="C")
        indices = cp.full((len(q), 3), -1, dtype=cp.int64)
        uncertain = cp.empty(len(q), dtype=cp.uint8)
        _NEIGHBORS(((len(q) + 3) // 4,), (128,),
                   (self.sorted, self.indices, np.int32(len(self.features)), q, np.int32(len(q)),
                    np.float64(radius), indices, uncertain))
        found = indices.get()
        tied = uncertain.get().astype(bool)
        if tied.any():
            if self.cpu_tree is None:
                self.cpu_tree = cKDTree(self.features)
            dist, ids = self.cpu_tree.query(queries[tied], k=3)
            found[tied] = np.where(dist < radius, ids, -1)
        return found
