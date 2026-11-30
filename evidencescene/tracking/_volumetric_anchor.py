"""A bounded projective TSDF in the initial tracking gauge for GPU pose refinement."""
import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import distance, lift, transform


class VolumetricAnchor:
    side = 72

    def __init__(self):
        self.views = []
        self.bits = cp.indices((2, 2, 2)).reshape(3, -1).T
        self.signs = self.bits * 2 - 1

    def initialize(self, points):
        lo, hi = np.percentile(points, [2, 98], axis=0)
        self.pitch = max(.0015, 2 * max(hi - lo) / self.side)
        self.origin = cp.asarray((hi + lo) * .5 - self.pitch * (self.side - 1) / 2,
                                 dtype=cp.float32)
        shape = (self.side,) * 3
        self.weight = cp.zeros(shape, dtype=cp.float32)
        self.field = cp.zeros_like(self.weight)
        indices = cp.indices(shape, dtype=cp.float32).reshape(3, -1).T
        self.positions = self.origin + indices * self.pitch

    def integrate(self, pose, mask, depth, k):
        measured = cp.asarray(np.where(mask, depth, 0), dtype=cp.float32)
        camera = self.positions @ cp.asarray(pose[:3,:3].T, dtype=cp.float32)
        camera += cp.asarray(pose[:3,3], dtype=cp.float32)
        z = camera[:,2]
        uv = camera[:,:2] / cp.maximum(z[:,None], .001)
        uv *= cp.asarray(k.diagonal()[:2], dtype=cp.float32)
        uv += cp.asarray(k[:2,2], dtype=cp.float32)
        # Evaluate the depth and its derivatives at the same continuous pixel.
        # A discontinuity between the four sensor samples invalidates this update.
        x, y = cp.floor(uv).astype(cp.int32).T
        h, w = measured.shape
        valid = (x >= 0) & (x < w-1) & (y >= 0) & (y < h-1) & (z > .01)
        ax, ay = (uv - cp.floor(uv)).T
        u, v = x.clip(0,w-2), y.clip(0,h-2)
        z00, z10 = measured[v,u], measured[v,u+1]
        z01, z11 = measured[v+1,u], measured[v+1,u+1]
        low = cp.minimum(cp.minimum(z00,z10),cp.minimum(z01,z11))
        high = cp.maximum(cp.maximum(z00,z10),cp.maximum(z01,z11))
        valid &= (low > 0) & (high-low < 3*self.pitch)
        observed = (1-ay)*((1-ax)*z00+ax*z10)+ay*((1-ax)*z01+ax*z11)
        du = (1-ay)*(z10-z00)+ay*(z11-z01)
        dv = (1-ax)*(z01-z00)+ax*(z11-z10)
        safe_z = cp.maximum(z,.01)
        nx, ny = du*k[0,0]/safe_z, dv*k[1,1]/safe_z
        nz = -1-(nx*camera[:,0]+ny*camera[:,1])/safe_z
        # The projective residual is a first-order Euclidean distance after
        # division by its camera-space gradient magnitude.
        incidence = 1/cp.sqrt(nx*nx+ny*ny+nz*nz)
        residual = (observed-z)*incidence
        valid &= (cp.abs(residual) < 4*self.pitch) & (incidence > .25)
        vote = cp.where(valid, cp.minimum(1.,incidence)**2, 0)
        weight = self.weight.ravel()
        field = self.field.ravel()
        field += (residual-field)*vote/cp.maximum(weight+vote,1e-6)
        weight += vote

    def linearize(self, points, pivot):
        grid = (points - self.origin) / self.pitch
        lower = cp.floor(grid).astype(cp.int32)
        frac = grid - lower
        indices = (lower[:,None,:] + self.bits).clip(0,self.side-1)
        coords = tuple(indices[:,:,i] for i in range(3))
        values = self.field[coords]
        factors = cp.where(self.bits[None,:,:] > 0, frac[:,None,:], 1-frac[:,None,:])
        residual = (values * factors.prod(2)).sum(1)
        grad = cp.stack([
            (values*self.signs[None,:,i]*factors[:,:,(i+1)%3]*factors[:,:,(i+2)%3]).sum(1)
            / self.pitch for i in range(3)
        ], axis=1)
        valid = ((lower >= 0) & (lower < self.side - 1)).all(1)
        valid &= (self.weight[coords] > 0).all(1) & (cp.abs(residual) < 2*self.pitch)
        norm = cp.linalg.norm(grad,axis=1)
        valid &= (norm > .3) & (norm < 5)
        # Scale rotational columns into comparable units for the rank test.
        radius = self.pitch * self.side / 4
        jac = cp.column_stack((cp.cross(points-pivot, grad)/radius, grad))
        weight = valid / (1 + (residual/self.pitch)**2)
        packed = cp.column_stack((jac, residual))
        normal = (packed.T * weight) @ packed
        return normal.get(), int(valid.sum().get()), radius

    def refine(self, pose, mask, depth, k):
        interior = cv2.erode(mask, np.ones((3,3), np.uint8))
        y, x = np.nonzero(interior[::2,::2] & (depth[::2,::2] > 0))
        if len(x) < 40:
            return pose
        x, y = 2*x, 2*y
        camera = lift(np.column_stack((x,y)), depth[y,x], k)
        inverse = np.linalg.inv(pose)
        if not self.views:
            self.initialize(transform(camera, inverse))
        else:
            for _ in range(2):
                points = transform(camera, inverse)
                center = points.mean(0)
                normal, count, radius = self.linearize(cp.asarray(points, dtype=cp.float32),
                                                       cp.asarray(center, dtype=cp.float32))
                if count < max(40, .20*len(points)):
                    break
                step = np.linalg.lstsq(normal[:6,:6], -normal[:6,6], rcond=.025)[0]
                angle, shift = step[:3]/radius, step[3:]
                scale = min(.65, .03/max(np.linalg.norm(angle),1e-12),
                            .003/max(np.linalg.norm(shift),1e-12))
                rot = cv2.Rodrigues(angle.astype(float)*scale)[0]
                delta = np.eye(4)
                delta[:3,:3] = rot
                delta[:3,3] = center + shift*scale - rot@center
                inverse = delta@inverse
            pose = np.linalg.inv(inverse)
        if len(self.views)<64 and all(distance(v,pose)>.13 for v in self.views):
            self.integrate(pose, interior, depth, k)
            self.views.append(pose)
        return pose
