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
    double fx, double fy, double cx, double cy) {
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
        const float* values = image + (py*width+px)*6;
        for (int k=0; k<6; k++) sample[k] += weight * values[k];
    }
    float* out = errors + j*6;
    const float* ref = source + i*4;
    for (int k=0; k<4; k++) out[k] = sample[k]-ref[k];
    out[4] = sample[4]-z;
    out[5] = sample[5]>.7f && sample[4]>0.f && z>0.;
}
"""


class TargetSurface:
    def __init__(self, frame, cp):
        self.count = 0
        mask = np.asarray(frame.mask > 0, np.uint8)
        left, top, width, height = cv2.boundingRect(mask)
        if not width or not height:
            return
        # Distance and Gaussian kernels need surrounding background at the
        # crop boundary. Projection still uses the original sensor calibration.
        x0, y0 = max(0, left-12), max(0, top-12)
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
        self.camera = tuple(np.float64(v) for v in (
            frame.intrinsics[0,0], frame.intrinsics[1,1], frame.intrinsics[0,2]-x0, frame.intrinsics[1,2]-y0))
        signed = cv2.distanceTransform(1-mask, cv2.DIST_L2, 3)-cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        strong = (mask > 0) & (depth > 0) & (np.abs(depth-median) < width_m)
        self.images, self.refs, self.intensity = [], [], []
        for sigma in (2.5, 1.):
            def smooth(values, support):
                w = cv2.GaussianBlur(support.astype(np.float32), (0,0), sigma)
                if values.ndim == 3:
                    w, support = w[:,:,None], support[:,:,None]
                filtered = cv2.GaussianBlur((values*support).astype(np.float32), (0,0), sigma)
                return filtered / np.maximum(w, 1e-6)
            colors = smooth(rgb, mask > 0)
            fields = np.dstack((signed, colors, smooth(depth, strong), mask)).astype(np.float32)
            self.images.append(cp.asarray(fields))
            self.refs.append(cp.asarray(np.ascontiguousarray(fields[y,x,:4])))
            self.intensity.append(colors[y,x].mean(axis=1))

    def errors(self, other, poses, level, kernel, cp):
        image = other.images[level]
        height, width = image.shape[:2]
        n = self.count * len(poses)
        output = cp.empty((len(poses), self.count, 6), cp.float32)
        kernel(((n+127)//128,), (128,), (
            self.xyz, self.refs[level], image, cp.asarray(np.ascontiguousarray(poses)), output,
            np.int32(self.count), np.int32(len(poses)), np.int32(width), np.int32(height), *other.camera))
        return output.get()


def exposure_corrected(errors, fit):
    """Estimate exposure only on fitting cells with compatible projected range."""
    for e in errors:
        usable = fit & (e[:,5] > 0) & (abs(e[:,4]) < .02) & (abs(e[:,0]) < 5)
        if usable.sum() >= 12:
            e[:,1:4] -= np.median(e[usable,1:4], axis=0)
    return errors


def dense_link(previous, current, motion_priors=None):
    import cupy as cp

    a, b = TargetSurface(previous, cp), TargetSurface(current, cp)
    if not a.count or not b.count:
        return None
    kernel = cp.RawKernel(_SAMPLE, "sample")

    def matrices(parameters):
        poses = np.broadcast_to(np.eye(4), (len(parameters),4,4)).copy()
        for pose, params in zip(poses, parameters, strict=True):
            pose[:3,:3] = cv2.Rodrigues(params[:3])[0]
            pose[:3,3] = b.center+.01*params[3:]-pose[:3,:3]@a.center
        return poses

    def residual(parameters, level, *, withheld=False):
        poses = matrices(np.atleast_2d(parameters))
        blocks = []
        for source, dest, batch in ((a,b,poses),(b,a,np.linalg.inv(poses))):
            full = source.errors(dest, batch, level, kernel, cp)
            e = exposure_corrected(full, ~source.held)[:,source.held if withheld else ~source.held]
            visible = e[:,:,5] > 0
            blocks.extend((e[:,:,0].clip(-8,8)/2,
                           np.where(visible,e[:,:,4].clip(-.035,.035),.025)/.006,
                           np.where(visible[:,:,None],e[:,:,1:4].clip(-70,70),50).reshape(len(batch),-1)/24))
        return np.concatenate(blocks, axis=1).astype(np.float64)

    steps = np.array([.008,.008,.008,.015,.015,.025])
    directions = np.diag(steps)
    def jacobian(t, level):
        values = residual(np.vstack((t+directions,t-directions)), level)
        return ((values[:6]-values[6:])/(2*steps[:,None])).T

    params = np.zeros(6)
    proposals = None
    if motion_priors is not None:
        initial = [params]
        for motion in motion_priors:
            rot = motion[:3, :3]
            angle = cv2.Rodrigues(rot)[0].ravel()
            shift = (rot @ a.center + motion[:3, 3] - b.center) / .01
            initial.extend((np.r_[angle, shift], np.r_[angle, [0., 0., 0.]]))
        source_axes = cp.asnumpy(cp.linalg.eigh(cp.cov(a.xyz.T))[1])
        target_axes = cp.asnumpy(cp.linalg.eigh(cp.cov(b.xyz.T))[1])
        for signs in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)):
            rot = target_axes @ np.diag(signs) @ source_axes.T
            if np.linalg.det(rot) < 0:
                rot = target_axes @ np.diag([-signs[0], signs[1], signs[2]]) @ source_axes.T
            initial.append(np.r_[cv2.Rodrigues(rot)[0].ravel(), [0., 0., 0.]])
        proposals = np.asarray(initial)
        errors = residual(proposals, 0)
        params = proposals[np.argmin(np.mean(np.sqrt(1 + errors * errors) - 1, axis=1))]
    for level in range(2):
        params = least_squares(lambda t: residual(t,level)[0], params,
                               jac=lambda t: jacobian(t,level), loss="soft_l1", max_nfev=16).x

    pose = matrices([params])
    if proposals is not None:
        # Discard an orientation if the held-out surfaces also explain a substantially different turn.
        angles = np.array([cv2.Rodrigues(p[:3, :3] @ pose[0, :3, :3].T)[0].ravel() for p in matrices(proposals)])
        alternatives = proposals[np.linalg.norm(angles, axis=1) > np.deg2rad(45)]
        if len(alternatives):
            errors = residual(np.vstack((params, alternatives)), 1, withheld=True)
            costs = np.mean(np.sqrt(1 + errors * errors) - 1, axis=1)
            if costs[0] > .9 * np.min(costs[1:]):
                return None
    checks = []
    for source, dest, batch in ((a,b,pose),(b,a,np.linalg.inv(pose))):
        errors = source.errors(dest,batch,1,kernel,cp)
        e = exposure_corrected(errors, ~source.held)[0,source.held]
        comparable = (e[:,5]>0) & (abs(e[:,4])<.02) & (abs(e[:,0])<5)
        good = comparable & (abs(e[:,4])<.012) & (abs(e[:,0])<4) & (abs(e[:,1:4]).max(axis=1)<35)
        regions = np.unique(source.cells[source.held][good],axis=0)
        if good.mean()<.55 or len(regions)<4 or comparable.sum()<8:
            return None
        source_color = source.intensity[1][source.held][comparable]
        observed_color = source_color + e[comparable,1:4].mean(axis=1)
        if min(source_color.std(), observed_color.std())<=5:
            return None
        correlation = float(np.corrcoef(source_color,observed_color)[0,1])
        if not np.isfinite(correlation) or correlation<.75:
            return None
        checks.append(dict(coverage=float(good.mean()), checked_cells=len(regions),
                           median_mm=float(np.median(abs(e[good,4]))*1000), texture_correlation=correlation))
    return pose[0], dict(method="bidirectional_measured_surface", source_hash=previous.evidence_hash,
                         target_hash=current.evidence_hash, forward=checks[0], reverse=checks[1])
