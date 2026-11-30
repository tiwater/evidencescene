"""A bounded projective TSDF in the initial tracking gauge for GPU pose refinement."""
import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import rigid

from ._multiview_registration import distance, lift, transform


class VolumetricAnchor:
    side = 72

    def __init__(self):
        self.views = []
        self.pending = None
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
        self.color = cp.zeros_like(self.weight)
        self.square = cp.zeros_like(self.weight)
        indices = cp.indices(shape, dtype=cp.float32).reshape(3, -1).T
        self.positions = self.origin + indices * self.pitch

    def integrate(self, pose, image, mask, depth, k):
        measured = cp.asarray(np.where(mask, depth, 0), dtype=cp.float32)
        camera = self.positions @ cp.asarray(pose[:3,:3].T, dtype=cp.float32)
        camera += cp.asarray(pose[:3,3], dtype=cp.float32)
        z = camera[:,2]
        uv = camera[:,:2] / cp.maximum(z[:,None], .001)
        uv *= cp.asarray(k.diagonal()[:2], dtype=cp.float32)
        uv += cp.asarray(k[:2,2], dtype=cp.float32)
        x, y = cp.rint(uv).astype(cp.int32).T
        h, w = measured.shape
        observed = measured[y.clip(0,h-1), x.clip(0,w-1)]
        residual = observed - z
        valid = (x>=0) & (x<w) & (y>=0) & (y<h) & (z>0) & (observed>0)
        valid &= cp.abs(residual) < 4 * self.pitch
        weight = self.weight.ravel()
        field = self.field.ravel()
        # One vote per selected raw view. A pixel observed for many consecutive
        # frames cannot drown out the first observation of the same surface.
        field += cp.where(valid, (residual - field) / (weight + 1), 0)
        observed_color = cp.asarray(image)[y.clip(0,h-1), x.clip(0,w-1)]
        for values, measurement in ((self.color,observed_color),(self.square,observed_color**2)):
            values = values.ravel()
            values += cp.where(valid,(measurement-values)/(weight+1),0)
        weight += valid

    def linearize(self, points, pivot, observed_color):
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
        color = self.color[coords]
        blend = factors.prod(2)
        predicted = (color * blend).sum(1)
        variance = cp.maximum(0,(self.square[coords]*blend).sum(1)-predicted**2)
        sigma = cp.sqrt(12**2+variance)
        color_grad = cp.stack([
            (color*self.signs[None,:,i]*factors[:,:,(i+1)%3]*factors[:,:,(i+2)%3]).sum(1)
            / self.pitch for i in range(3)
        ],axis=1)
        # Geometry constrains motion normal to the surface. Use the in-plane
        # intensity gradient to constrain the remaining tangential directions.
        color_grad -= grad * ((color_grad*grad).sum(1)/cp.maximum(norm**2,.01))[:,None]
        gain = self.pitch/sigma
        color_grad *= gain[:,None]
        difference = predicted-observed_color
        color_weight = valid/(1+(difference/sigma)**2)
        color_jac = cp.column_stack((cp.cross(points-pivot,color_grad)/radius,color_grad,
                                     gain, difference*gain))
        photo = (color_jac.T * color_weight) @ color_jac
        # Eliminate one common illumination offset from this frame's normal system.
        ids = [0,1,2,3,4,5,7]
        normal += photo[cp.ix_(cp.asarray(ids),cp.asarray(ids))] - (
            photo[ids,6,None]*photo[6,ids][None,:]/cp.maximum(photo[6,6],1e-12)
        )
        return normal.get(), int(valid.sum().get()), radius

    def refine(self, pose, gray, mask, depth, k):
        interior = cv2.erode(mask, np.ones((3,3), np.uint8))
        y, x = np.nonzero(interior[::2,::2] & (depth[::2,::2] > 0))
        if len(x) < 40:
            return pose
        x, y = 2*x, 2*y
        image = cv2.GaussianBlur(gray.astype(np.float32),(3,3),.8)
        observed_color = cp.asarray(image[y,x])
        camera = lift(np.column_stack((x,y)), depth[y,x], k)
        inverse = np.linalg.inv(pose)
        if not self.views:
            self.initialize(transform(camera, inverse))
        else:
            for _ in range(2):
                points = transform(camera, inverse)
                center = points.mean(0)
                normal, count, radius = self.linearize(cp.asarray(points, dtype=cp.float32),
                                                       cp.asarray(center, dtype=cp.float32),observed_color)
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
        if not self.views:
            self.integrate(pose,image,interior,depth,k)
            self.views.append(pose)
        else:
            self.confirm_or_defer(pose,gray,image,interior,depth,k)
        return pose

    def confirm_or_defer(self, pose, gray, image, mask, depth, k):
        if self.pending is not None:
            old,old_image,old_mask,old_depth,old_k,original,camera,pixels,confirmations,age = self.pending
            center = np.median(transform(camera,np.linalg.inv(original)),axis=0)
            expected = transform(camera,pose@np.linalg.inv(original))
            guess = (expected[:,:2]/np.maximum(.01,expected[:,2:])*k.diagonal()[:2]+k[:2,2]).astype(np.float32)
            opts=dict(winSize=(13,13),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            dst,fw,_=cv2.calcOpticalFlowPyrLK(old,gray,pixels,guess,**opts)
            back,rv,_=cv2.calcOpticalFlowPyrLK(gray,old,dst,pixels.copy(),**opts)
            x,y=np.rint(dst).astype(int).T
            h,w=gray.shape
            keep=(x>=0)&(y>=0)&(x<w)&(y<h)
            x,y=x.clip(0,w-1),y.clip(0,h-1)
            keep &= (fw.ravel()>0)&(rv.ravel()>0)&(np.linalg.norm(back-pixels,axis=1)<1)
            keep &= (mask[y,x]>0)&(depth[y,x]>0)
            target=lift(dst,depth[y,x],k)
            keep &= np.linalg.norm(target-expected,axis=1)<.015
            if keep.sum()>=12:
                relative=rigid(camera[keep],target[keep])
                keep &= np.linalg.norm(transform(camera,relative)-target,axis=1)<.005
                if len(np.unique(np.floor(dst[keep]/8),axis=0))>=10:
                    relative=rigid(camera[keep],target[keep])
                    confirmations.append(np.linalg.inv(relative)@pose)
            if len(confirmations)>=3:
                # These follow-up frames were processed before this depth image
                # entered the map. Their relative measurements must agree.
                spread=max(distance(a,b) for a in confirmations for b in confirmations)
                positions=[p[:3,:3]@center+p[:3,3] for p in confirmations]
                offset=max(np.linalg.norm(a-b) for a in positions for b in positions)
                if spread<.065 and offset<.006:
                    anchors=[original,*confirmations]
                    rot_step=np.mean([cv2.Rodrigues(p[:3,:3]@original[:3,:3].T)[0] for p in anchors],axis=0)
                    updated=original.copy()
                    updated[:3,:3]=cv2.Rodrigues(rot_step)[0]@original[:3,:3]
                    updated[:3,3]=np.mean([p[:3,:3]@center+p[:3,3] for p in anchors],axis=0)-updated[:3,:3]@center
                    self.integrate(updated,old_image,old_mask,old_depth,old_k)
                    self.views.append(updated)
                self.pending=None
            elif age>=6:
                self.pending=None
            else:
                self.pending=(*self.pending[:-1],age+1)
        if self.pending is None and len(self.views)<64 and all(distance(v,pose)>.13 for v in self.views):
            corners=cv2.goodFeaturesToTrack(gray,200,.002,4,mask=mask)
            if corners is None:
                return
            pixels=corners[:,0]
            x,y=np.rint(pixels).astype(int).T
            keep=depth[y,x]>0
            if keep.sum()>=12:
                camera=lift(pixels[keep],depth[y[keep],x[keep]],k)
                self.pending=(gray,image,mask,depth,k,pose,camera,pixels[keep],[],0)
