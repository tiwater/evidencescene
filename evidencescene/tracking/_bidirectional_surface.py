"""CUDA measurement of color, depth and silhouette agreement in both directions."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from ._multiview_registration import lift


# Evaluate all six pose perturbations for the numerical Jacobian in one launch.
# Source points and their held-out cells stay fixed throughout registration.
_SAMPLE = r"""
extern "C" __global__ void sample(
    const double* xyz, const float* source, const float* image, const double* poses,
    float* errors, int count, int batch, int width, int height,
    double fx, double fy, double cx, double cy, int x0, int y0, int sensor_w, int sensor_h) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count * batch) return;
    int i = j % count;
    const double* p = poses + (j / count) * 16;
    const double* a = xyz + i * 3;
    double x = p[0]*a[0] + p[1]*a[1] + p[2]*a[2] + p[3];
    double y = p[4]*a[0] + p[5]*a[1] + p[6]*a[2] + p[7];
    double z = p[8]*a[0] + p[9]*a[1] + p[10]*a[2] + p[11];
    double u = nearbyint((fx*x/fmax(z, .01) + cx)*32.)/32.;
    double v = nearbyint((fy*y/fmax(z, .01) + cy)*32.)/32.;
    int ix = floor(u), iy = floor(v);
    float dx = u-ix, dy = v-iy;
    float sample[6] = {};
    for (int ky=0; ky<2; ky++) for (int kx=0; kx<2; kx++) {
        int px = ix+kx, py = iy+ky;
        float weight = (kx ? dx : 1.f-dx)*(ky ? dy : 1.f-dy);
        if (px<0 || px>=width || py<0 || py>=height) {
            sample[0] += weight*8.f;
            continue;
        }
        const float* values = image + (py*width+px)*7;
        for (int k=0; k<6; k++) sample[k] += weight * values[k];
    }
    float* out = errors + j*8;
    const float* ref = source + i*4;
    for (int k=0; k<4; k++) out[k] = sample[k]-ref[k];
    out[4] = sample[4]-z;
    out[5] = sample[5]>.7f && sample[4]>0.f && z>0.;
    out[6] = z>0. && u+x0>=0 && v+y0>=0 && u+x0<=sensor_w-1 && v+y0<=sensor_h-1;
    int rx = (int)nearbyint(u), ry = (int)nearbyint(v);
    float front = (rx >= 0 && rx < width && ry >= 0 && ry < height)
                  ? image[(ry*width+rx)*7+6] : 0.f;
    out[7] = front > 0.f && z > front + .025;

}
"""


def measured_exterior(mask, depth):
    """Return sensor ranges only where adjacent exterior rays measure the same surface."""
    kernel = np.ones((3, 3), np.uint8)
    low = cv2.erode(depth, kernel)
    high = cv2.dilate(depth, kernel)
    reliable = (low > 0) & (high - low < .012) & (cv2.dilate(mask, kernel) == 0)
    return np.where(reliable, high, 0).astype(np.float32)


class TargetSurface:
    def __init__(self, frame):
        import cupy as cp

        self.evidence_hash = frame.evidence_hash
        self.count = 0
        mask = np.asarray(frame.mask > 0, np.uint8)
        left, top, width, height = cv2.boundingRect(mask)
        if not width or not height:
            return
        # Distance and Gaussian kernels need surrounding background at the
        # crop boundary. Projection still uses the original sensor calibration.
        x0, y0 = max(0, left-12), max(0, top-12)
        rows, cols = mask.shape
        self.sensor = tuple(np.int32(v) for v in (x0, y0, cols, rows))
        self.touches_edge = left == 0 or top == 0 or left + width == cols or top + height == rows
        crop = np.s_[y0:top+height+12, x0:left+width+12]
        mask, rgb = mask[crop], frame.color_rgb[crop]
        depth = frame.depth_mm[crop].astype(np.float32)*.001
        y, x = np.nonzero((mask > 0) & (depth > 0))
        if len(x) < 36:
            return
        z = depth[y, x]
        median = np.median(z)
        width_m = max(.025, 4*np.median(np.abs(z-median)))
        reliable = np.abs(z-median) < width_m
        x, y, z = x[reliable], y[reliable], z[reliable]
        if len(x) < 36:
            return
        indices = np.linspace(0, len(x)-1, min(900, len(x)), dtype=int)
        x, y, z = x[indices], y[indices], z[indices]
        uv = np.column_stack((x+x0, y+y0))
        xyz = lift(uv, z, frame.intrinsics)
        self.cells = uv//5
        self.held = (self.cells[:, 0]+2*self.cells[:, 1])%3 == 0
        if min(len(np.unique(self.cells[side], axis=0)) for side in (self.held, ~self.held)) < 4:
            return
        self.count = len(x)
        self.center = np.median(xyz, axis=0)
        self.xyz = cp.asarray(xyz)
        self.axes = np.linalg.eigh(np.cov(xyz.T))[1].T
        self.camera = tuple(np.float64(v) for v in (
            frame.intrinsics[0,0], frame.intrinsics[1,1], frame.intrinsics[0,2]-x0, frame.intrinsics[1,2]-y0))
        signed = cv2.distanceTransform(1-mask, cv2.DIST_L2, 3)-cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        strong = (mask > 0) & (depth > 0) & (np.abs(depth-median) < width_m)
        exterior = measured_exterior(mask, depth)
        self.has_foreground = bool(np.any((exterior > 0) & (exterior < median - .025)))
        self.images, self.refs, self.intensity = [], [], []
        for sigma in (2.5, 1.):
            def smooth(values, support):
                w = cv2.GaussianBlur(support.astype(np.float32), (0,0), sigma)
                if values.ndim == 3:
                    w, support = w[:,:,None], support[:,:,None]
                filtered = cv2.GaussianBlur((values*support).astype(np.float32), (0,0), sigma)
                return filtered / np.maximum(w, 1e-6)
            colors = smooth(rgb, mask > 0)
            fields = np.dstack((signed, colors, smooth(depth, strong), mask, exterior)).astype(np.float32)
            self.images.append(cp.asarray(fields))
            self.refs.append(cp.asarray(np.ascontiguousarray(fields[y,x,:4])))
            self.intensity.append(colors[y,x].mean(axis=1))

    def errors(self, other, poses, level, kernel, cp):
        image = other.images[level]
        height, width = image.shape[:2]
        n = self.count * len(poses)
        output = cp.empty((len(poses), self.count, 8), cp.float32)
        kernel(((n+127)//128,), (128,), (
            self.xyz, self.refs[level], image, cp.asarray(np.ascontiguousarray(poses)), output,
            np.int32(self.count), np.int32(len(poses)), np.int32(width), np.int32(height), *other.camera, *other.sensor))
        return output.get()


def exposure_corrected(errors, fit):
    """Estimate exposure only on fitting cells with compatible projected range."""
    for e in errors:
        usable = fit & (e[:,5] > 0) & (abs(e[:,4]) < .02) & (abs(e[:,0]) < 5)
        if usable.sum() >= 12:
            e[:,1:4] -= np.median(e[usable,1:4], axis=0)
    return errors


def dense_link(previous, current):
    return link_surfaces(TargetSurface(previous), TargetSurface(current))


def link_surfaces(a, b, *, clipped=False, occluded=False):
    """Fit and verify two prepared observations without rebuilding their image pyramids."""
    import cupy as cp

    if not a.count or not b.count:
        return None
    if clipped and not (a.touches_edge or b.touches_edge):
        return None
    if occluded and not (a.has_foreground or b.has_foreground):
        return None
    kernel = cp.RawKernel(_SAMPLE, "sample")

    def matrices(parameters):
        poses = np.broadcast_to(np.eye(4), (len(parameters),4,4)).copy()
        for pose, params in zip(poses, parameters, strict=True):
            pose[:3,:3] = cv2.Rodrigues(params[:3])[0]
            pose[:3,3] = b.center+.01*params[3:]-pose[:3,:3]@a.center
        return poses

    def residual(parameters, level):
        poses = matrices(np.atleast_2d(parameters))
        blocks = []
        for source, dest, batch in ((a,b,poses),(b,a,np.linalg.inv(poses))):
            full = source.errors(dest, batch, level, kernel, cp)
            e = exposure_corrected(full, ~source.held)[:,~source.held]
            visible = e[:,:,5] > 0
            contour = e[:,:,0].clip(-8,8)/2
            depth = np.where(visible,e[:,:,4].clip(-.035,.035),.025)/.006
            color = np.where(visible[:,:,None],e[:,:,1:4].clip(-70,70),50)/24
            if clipped or occluded:
                # A projected ray beyond the physical sensor has no observed
                # color, range or silhouette. An in-image crop miss still does.
                observed = e[:,:,6] > 0
                if occluded:
                    observed &= e[:, :, 7] == 0
                weight = observed / np.sqrt(np.maximum(observed.mean(axis=1, keepdims=True), .4))
                contour, depth, color = contour*weight, depth*weight, color*weight[:,:,None]
            blocks.extend((contour, depth, color.reshape(len(batch),-1)))
        return np.concatenate(blocks, axis=1).astype(np.float64)

    steps = np.array([.008,.008,.008,.015,.015,.025])
    directions = np.diag(steps)
    def jacobian(t, level):
        values = residual(np.vstack((t+directions,t-directions)), level)
        return ((values[:6]-values[6:])/(2*steps[:,None])).T

    params = np.zeros(6)
    for level in range(2):
        params = least_squares(lambda t: residual(t,level)[0], params,
                               jac=lambda t: jacobian(t,level), loss="soft_l1", max_nfev=16).x

    pose = matrices([params])
    checks = []
    for source, dest, batch in ((a,b,pose),(b,a,np.linalg.inv(pose))):
        errors = source.errors(dest,batch,1,kernel,cp)
        e = exposure_corrected(errors, ~source.held)[0,source.held]
        if clipped or occluded:
            within = e[:,6] > 0
            if occluded:
                within &= e[:, 7] == 0
            if within.mean() < .4:
                return None
        else:
            within = np.ones(len(e), dtype=bool)
        comparable = within & (e[:,5]>0) & (abs(e[:,4])<.02) & (abs(e[:,0])<5)
        good = comparable & (abs(e[:,4])<.012) & (abs(e[:,0])<4) & (abs(e[:,1:4]).max(axis=1)<35)
        regions = np.unique(source.cells[source.held][good],axis=0)
        if good[within].mean()<.55 or len(regions)<4 or comparable.sum()<8:
            return None
        source_color = source.intensity[1][source.held][comparable]
        observed_color = source_color + e[comparable,1:4].mean(axis=1)
        if min(source_color.std(), observed_color.std())<=5:
            return None
        correlation = float(np.corrcoef(source_color,observed_color)[0,1])
        if not np.isfinite(correlation) or correlation<.75:
            return None
        checks.append(dict(coverage=float(good[within].mean()), checked_cells=len(regions),
                           median_mm=float(np.median(abs(e[good,4]))*1000), texture_correlation=correlation))
        if occluded:
            checks[-1]["measured_occluder_fraction"] = float(e[:, 7].mean())
        if clipped:
            checks[-1]["in_sensor_fraction"] = float(within.mean())
    if clipped and min(c["in_sensor_fraction"] for c in checks) > .95:
        return None
    method = "bidirectional_sensor_clipped_surface" if clipped else "bidirectional_measured_surface"
    if occluded:
        if max(c["measured_occluder_fraction"] for c in checks) < .12:
            return None
        margin = orientation_margin(a, b, pose[0], kernel, cp)
        if margin < .045:
            return None
        method = "bidirectional_surface_with_measured_foreground"
        for check in checks:
            check["alternative_rotation_margin"] = margin
    return pose[0], dict(method=method, source_hash=a.evidence_hash,
                         target_hash=b.evidence_hash, forward=checks[0], reverse=checks[1])


def orientation_margin(source, target, pose, kernel, cp):
    """Score widely separated rotations on validation rays after foreground censoring."""
    from ._measured_patch_gauge import challenge_axes

    turns = challenge_axes(source.axes @ pose[:3, :3].T)
    poses = np.repeat(pose[None], len(turns) + 1, axis=0)
    poses[1:, :3, :3] = turns @ pose[:3, :3]
    pivot = pose[:3, :3] @ source.center + pose[:3, 3]
    poses[1:, :3, 3] = pivot - poses[1:, :3, :3] @ source.center
    scores = []
    for start in range(0, len(poses), 8):
        batch = poses[start:start + 8]
        directions = []
        for a, b, matrices in ((source, target, batch), (target, source, np.linalg.inv(batch))):
            e = exposure_corrected(a.errors(b, matrices, 1, kernel, cp), ~a.held)[:, a.held]
            observed = (e[:, :, 6] > 0) & (e[:, :, 7] == 0)
            color = np.maximum(0, 1 - np.abs(e[:, :, 1:4]).max(axis=2) / 32)
            depth = np.maximum(0, 1 - abs(e[:, :, 4]) / .015)
            support = observed * (e[:, :, 5] > 0) * color * depth
            directions.append(support.sum(axis=1) / np.maximum(observed.sum(axis=1), .55 * observed.shape[1]))
        scores.extend(np.minimum(*directions))
    return float(scores[0] - max(scores[1:]))
