"""Compare rigid motion hypotheses against free space actually observed by a depth sensor."""
import cv2
import cupy as cp
import numpy as np
from scipy.spatial.transform import Rotation
from ._multiview_registration import lift


class Surface:
    def __init__(self, frame):
        z = np.ascontiguousarray(frame.depth_mm, dtype=np.uint16)
        mask = np.uint8(frame.mask > 0)
        kernel = np.ones((3, 3), np.uint8)
        low = cv2.erode(z, kernel)
        high = cv2.dilate(z, kernel)
        good = (cv2.erode(mask, kernel) > 0) & (low > 0) & (high-low < 15)
        y, x = np.nonzero(good)
        self.ready = False
        if len(x) < 64:
            return
        # Use a regular sampling of measured object regions. Fit samples and
        # validation samples come from different original image cells.
        cell = np.column_stack((x//3, y//3))
        _, take = np.unique(cell, axis=0, return_index=True)
        if len(take) > 1024:
            take = take[np.linspace(0, len(take)-1, 1024, dtype=int)]
        x, y = x[take], y[take]
        xyz = lift(np.column_stack((x, y)), z[y, x]*.001, frame.intrinsics)
        held = (x//7 + 2*(y//7)) % 4 == 0
        if min(held.sum(), (~held).sum()) < 12:
            return
        rgb = frame.color_rgb[y, x]
        self.samples = [cp.asarray(np.column_stack((xyz[use], rgb[use])), dtype=cp.float32)
                        for use in (~held, held)]
        # Re-examine all original readings in withheld regions when comparing
        # the two finalists. The fit never sees any sample from these cells.
        vy, vx = np.nonzero(good)
        use = (vx//7 + 2*(vy//7)) % 4 == 0
        vx, vy = vx[use], vy[use]
        if len(vx) > 4096:
            subset = np.linspace(0, len(vx)-1, 4096, dtype=int)
            vx, vy = vx[subset], vy[subset]
        self.validation_cells = np.column_stack((vx//7, vy//7))
        held_xyz = lift(np.column_stack((vx, vy)), z[vy, vx]*.001, frame.intrinsics)
        self.samples[1] = cp.asarray(np.column_stack((held_xyz, frame.color_rgb[vy, vx])), dtype=cp.float32)
        self.center = np.median(xyz, axis=0)
        _, axes = np.linalg.eigh(np.cov(xyz.T))
        self.axes = axes.T
        lo, hi = np.percentile(xyz, [5, 95], axis=0)
        self.radius = max(.008, np.max(hi-lo)*.5)
        self.pivot = self.center + self.center/np.linalg.norm(self.center)*self.radius*.5
        self.intrinsics = np.asarray(frame.intrinsics, dtype=np.float32)
        # Including non-target depth is essential. An occluder can hide a
        # predicted surface, whereas a farther return exposes empty space.
        self.low = cp.asarray(low)
        self.depth = cp.asarray(z)
        self.mask = cp.asarray(mask)
        self.color = cp.asarray(frame.color_rgb)
        self.ready = True


_EVALUATE = cp.RawKernel(r"""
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
""", "observations")


def direction(source, target, poses, held, *, individual=False):
    samples = source.samples[int(held)]
    n = len(samples)
    P = cp.asarray(poses, dtype=cp.float32, order="C")
    out = cp.empty((len(P), n, 4), dtype=cp.float32)
    h, w = target.depth.shape
    k = target.intrinsics
    _EVALUATE(((n+127)//128, len(P)), (128,), (
        samples, np.int32(n), P, target.low, target.depth, target.mask, target.color, np.int32(w), np.int32(h),
        k[0, 0], k[1, 1], k[0, 2], k[1, 2], out))
    return out.get() if individual else out.mean(axis=1).get()


def evidence(a, b, poses, held=False):
    return np.stack((direction(a, b, poses, held), direction(b, a, np.linalg.inv(poses), held)), axis=1)


def cost(e):
    seen, free, same_surface, same_color = np.moveaxis(e, -1, 0)
    # Co-visible material can be a small part of a rotating object.
    # Do not reward incorrect rotations for superimposing broad smooth faces.
    return (free/np.maximum(.1, seen) + 3*np.maximum(0., .18-same_surface)
            + np.maximum(0., .08-same_color) + 2*np.maximum(0., .45-seen)).sum(axis=1)


def poses_at(rotations, translations, pivot):
    poses = np.broadcast_to(np.eye(4), (len(rotations), 4, 4)).copy()
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = translations - rotations @ pivot
    return poses


def paired_energy(e):
    seen, penetration, contact, colored = np.moveaxis(e, -1, 0)
    return (penetration/np.maximum(.1, seen) + .15*(1-contact) + .1*(1-colored)
            + 2*np.maximum(0., .45-seen)).sum(axis=1)


def validate_correction(anchor, current, raw, fitted):
    checks = []
    candidates = np.stack((raw, fitted))
    for source, target, poses in ((anchor, current, candidates),
                                 (current, anchor, np.linalg.inv(candidates))):
        samples = direction(source, target, poses, True, individual=True)
        # Compare the same held-out points only when both poses project into
        # actually measured ranges. Missing depth cannot support either pose.
        observed = (samples[:, :, 0] > 0).all(axis=0)
        if observed.sum() < 12:
            return None
        _, group = np.unique(source.validation_cells[observed], axis=0, return_inverse=True)
        if group.max() < 5:
            return None
        displacement = samples[0, observed, 1] - samples[1, observed, 1]
        delta = np.bincount(group, weights=displacement)/np.bincount(group)
        improvement = float(delta.mean())
        lower = improvement - 2*delta.std(ddof=1)/np.sqrt(len(delta))
        fitted_observed = samples[1, observed]
        if fitted_observed[:, 2].mean() < .18 or fitted_observed[:, 3].mean() < .08:
            return None
        checks.append(dict(observed_cells=len(delta), improved_cells=int(np.sum(delta > .1)),
                           newly_contradicted_cells=int(np.sum(delta < -.1)),
                           mean_penetration_reduction=improvement, lower_bound=float(lower),
                           measured_surface_fraction=float(fitted_observed[:, 2].mean())))
    # One direction can falsify a pose when a protrusion is visible only
    # from that side. Require corroborating geometry in both directions,
    # a positive paired margin on at least one, and no net increase in
    # contradictions on either side.
    if min(c["mean_penetration_reduction"] for c in checks) <= 0:
        return None
    if not any(c["lower_bound"] > 0 and c["improved_cells"] >= 3 for c in checks):
        return None
    return dict(method="bidirectional_free_space_correction", forward=checks[0], reverse=checks[1])


class MotionHypotheses:
    """Track several causal motion explanations against recent and original observations."""
    def __init__(self):
        self.anchor = self.previous = None
        self.base_pose = None
        self.active = False
        self.source_hash = None
        self.correction = np.eye(4)
        self.correction_evidence = None
        self.pending = None

    def advance(self, frame, base):
        if base is None:
            self.pending = None
            return None, None
        current = Surface(frame)
        if not current.ready:
            self.pending = None
            if self.correction_evidence is None:
                return base, None
            return base @ np.linalg.inv(self.origin) @ self.correction @ self.origin, dict(
                self.correction_evidence, applied="propagated_by_primary_motion")
        if self.anchor is None:
            self.anchor = self.previous = current
            self.source_hash = frame.evidence_hash
            self.origin = base.copy()
            self.base_pose = base.copy()
            self.poses = np.eye(4)[None]
            self.velocity = np.eye(4)[None]
            self.scores = np.zeros(1)
            return base, None
        raw = base @ np.linalg.inv(self.origin)
        inc = base @ np.linalg.inv(self.base_pose)
        center = self.anchor.pivot
        if not self.active and (np.trace(raw[:3, :3]) < 1+2*np.cos(.05) or
                                np.linalg.norm(raw[:3, :3]@center+raw[:3,3]-center) > .004):
            self.active = True
        if not self.active:
            self.poses, self.velocity = raw[None], inc[None]
            self.previous, self.base_pose = current, base.copy()
            return base, None
        prior = inc @ self.poses
        extrapolated = self.velocity @ self.poses
        parents = np.concatenate((prior, extrapolated, raw[None]))
        paths = np.r_[np.arange(len(prior)), np.arange(len(prior)), 0]
        history = np.r_[self.scores, self.scores, self.scores.min()]
        pivot = self.anchor.pivot
        axes = np.vstack((np.zeros(3), np.eye(3), -np.eye(3), self.anchor.axes, -self.anchor.axes))
        # Perturb around the observed surface center so a change of rotation
        # does not imply a large translation about the camera origin.
        rv = np.vstack((axes[:1], axes[1:]*.10, axes[1:]*.24))
        rotations = Rotation.from_rotvec(rv).as_matrix()
        options, parents_id, penalties = [], [], []
        for index, p in enumerate(parents):
            center = p[:3, :3]@pivot+p[:3, 3]
            rots = p[:3, :3] @ rotations
            options.append(poses_at(rots, center, pivot))
            parents_id.extend([paths[index]]*len(rots))
            penalties.extend(history[index]*.65 + .02*np.linalg.norm(rv, axis=1))
            shifts = axes[1:7]*.005
            options.append(poses_at(np.broadcast_to(p[:3, :3], (6,3,3)), center+shifts, pivot))
            parents_id.extend([paths[index]]*6)
            penalties.extend([history[index]*.65+.002]*6)
        candidates = np.concatenate(options)
        parents_id = np.array(parents_id)
        relative = candidates @ np.linalg.inv(self.poses[parents_id])
        absolute_checks = evidence(self.anchor, current, candidates)
        motion_checks = evidence(self.previous, current, relative)
        energies = cost(absolute_checks) + paired_energy(motion_checks) + penalties
        centers = candidates[:, :3, :3] @ pivot + candidates[:, :3, 3]
        selected = []
        for j in np.argsort(energies, kind="stable"):
            if selected:
                close = (np.einsum('ijk,jk->i',candidates[selected,:3,:3],candidates[j,:3,:3]) > 1+2*np.cos(.09))
                if np.any(close & (np.linalg.norm(centers[selected]-centers[j],axis=1)<.004)):
                    continue
            selected.append(j)
            if len(selected)==8:
                break
        self.velocity = relative[selected]
        self.poses = candidates[selected]
        self.scores = energies[selected]-energies[selected[0]]
        self.previous = current
        self.base_pose = base.copy()
        best = self.poses[0]
        incumbent = raw @ self.correction
        # A confirmed correction updates the alignment of the primary map to
        # the original gauge. Carry that alignment through ordinary measured
        # updates until new depth evidence favors a different alignment.
        contenders = [best]
        if self.correction_evidence is not None:
            contenders.append(raw)
        proposed = min(contenders, key=lambda p: float(cost(evidence(self.anchor, current, p[None]))[0]))
        validation = validate_correction(self.anchor, current, incumbent, proposed)
        if validation is not None:
            alignment = np.linalg.inv(raw) @ proposed
            if self.pending is not None:
                close = np.trace(self.pending[:3, :3].T @ alignment[:3, :3]) > 1+2*np.cos(.20)
                shift = np.linalg.norm((self.pending[:3] - alignment[:3]) @ np.r_[pivot, 1.])
                if close and shift < .015:
                    self.correction = alignment
                    self.correction_evidence = dict(validation, source_hash=self.source_hash,
                                                    verified_hash=frame.evidence_hash)
                    self.pending = None
                    return proposed @ self.origin, dict(self.correction_evidence, applied="measured")
            self.pending = alignment
        else:
            self.pending = None
        if self.correction_evidence is None:
            return base, None
        return incumbent @ self.origin, dict(self.correction_evidence, applied="propagated_by_primary_motion")
