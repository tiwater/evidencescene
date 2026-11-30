"""Bounded CUDA surfel registration from registered masked depth and intensity."""
import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import distance, lift, transform


class SurfelRegistration:
    side = 80

    def __init__(self):
        self.views = []
        self.neighbors = cp.indices((3,3,3)).reshape(3,-1).T.astype(cp.int32)-1

    @staticmethod
    def observe(gray, mask, z, k):
        mask = cv2.erode(mask,np.ones((5,5),np.uint8))
        y,x = np.nonzero(mask[2:-2:2,2:-2:2])
        x,y = x*2+2,y*2+2
        uv = np.column_stack((x,y))
        points = lift(uv,z[y,x],k)
        dz = np.stack([z[y+dy,x+dx] for dx,dy in ((2,0),(-2,0),(0,2),(0,-2))])
        good = (dz.min(0)>0)&(dz.max(0)-dz.min(0)<.012)&(z[y,x]>0)
        u = lift(uv+[2,0],dz[0],k)-lift(uv-[2,0],dz[1],k)
        v = lift(uv+[0,2],dz[2],k)-lift(uv-[0,2],dz[3],k)
        normals = np.cross(v,u)
        length = np.linalg.norm(normals,axis=1)
        good &= length>1e-8
        return points[good], normals[good]/length[good,None], gray[y[good],x[good]]

    def store(self, points, normals, colors):
        cell = cp.floor((points-self.origin)/self.pitch).astype(cp.int32)
        ok = ((cell>=0)&(cell<self.side)).all(1)
        cell = cell[ok]
        ids = (cell[:,0]*self.side+cell[:,1])*self.side+cell[:,2]
        keys, indices = cp.unique(ids,return_inverse=True)
        count = cp.bincount(indices)
        values = cp.column_stack((points[ok],normals[ok],colors[ok]))
        averaged = cp.stack([cp.bincount(indices,weights=col)/count for col in values.T],axis=1)
        old = self.count[keys]
        self.data[keys] += (averaged-self.data[keys])/(1+old[:,None])
        self.count[keys] += 1

    def refine(self, pose, gray, mask, z, k):
        points, normals, colors = self.observe(gray,mask,z,k)
        if len(points)<40:
            return pose
        inv = np.linalg.inv(pose)
        source = cp.asarray(points,dtype=cp.float32)
        direction = cp.asarray(normals,dtype=cp.float32)
        color = cp.asarray(colors,dtype=cp.float32)
        if not self.views:
            lo, hi = np.percentile(transform(points,inv),[2,98],axis=0)
            self.pitch = max(.0015,2*max(hi-lo)/self.side)
            self.origin = cp.asarray((hi+lo)*.5-self.pitch*self.side/2,dtype=cp.float32)
            self.data = cp.zeros((self.side**3,7),dtype=cp.float32)
            self.count = cp.zeros(self.side**3,dtype=cp.float32)
        for _ in range(3 if self.views else 0):
            rot = cp.asarray(inv[:3,:3],dtype=cp.float32)
            q = source@rot.T+cp.asarray(inv[:3,3],dtype=cp.float32)
            rays = direction@rot.T
            cell = cp.floor((q-self.origin)/self.pitch).astype(cp.int32)
            lookup = cell[:,None,:]+self.neighbors
            limits = ((lookup>=0)&(lookup<self.side)).all(2)
            lookup = lookup.clip(0,self.side-1)
            ids = (lookup[:,:,0]*self.side+lookup[:,:,1])*self.side+lookup[:,:,2]
            data = self.data[ids]
            delta = q[:,None,:]-data[:,:,:3]
            alignment = (data[:,:,3:6]*rays[:,None,:]).sum(2)
            pixel_error = cp.abs(data[:,:,6]-color[:,None])
            valid = limits & (self.count[ids]>0) & (alignment>.75) & (pixel_error<36)
            cost = (delta**2).sum(2)/self.pitch**2 + (1-alignment)*2 + (pixel_error/24)**2
            chosen = cp.argmin(cp.where(valid,cost,1e6),axis=1)
            row = cp.arange(len(points))
            keep = valid[row,chosen]
            if int(keep.sum().get())<max(40,.15*len(points)):
                break
            hits = data[row,chosen]
            # Symmetric point-to-plane registration in the canonical frame.
            n = rays+hits[:,3:6]
            n /= cp.maximum(cp.linalg.norm(n,axis=1,keepdims=True),1e-8)
            error = (n*(q-hits[:,:3])).sum(1)
            pivot = cp.sum(q*keep[:,None],axis=0)/keep.sum()
            radius = self.pitch*self.side/4
            matrix = cp.column_stack((cp.cross(q-pivot,n)/radius,n,error))
            weight = keep/(1+(error/self.pitch)**2)
            system = ((matrix.T*weight)@matrix).get()
            step = np.linalg.lstsq(system[:6,:6],-system[:6,6],rcond=.025)[0]
            angle, shift = step[:3]/radius, step[3:]
            scale = min(.65,.03/max(np.linalg.norm(angle),1e-12),.003/max(np.linalg.norm(shift),1e-12))
            rot = cv2.Rodrigues(angle.astype(float)*scale)[0]
            center = pivot.get()
            delta = np.eye(4)
            delta[:3,:3],delta[:3,3] = rot,center+shift*scale-rot@center
            inv = delta@inv
        pose = np.linalg.inv(inv)
        if len(self.views)<64 and all(distance(v,pose)>.13 for v in self.views):
            rot = cp.asarray(inv[:3,:3],dtype=cp.float32)
            self.store(source@rot.T+cp.asarray(inv[:3,3],dtype=cp.float32),direction@rot.T,color)
            self.views.append(pose)
        return pose
