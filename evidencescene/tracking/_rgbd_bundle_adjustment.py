"""Bounded structureless RGB-D bundle adjustment on retained calibrated views."""
from dataclasses import dataclass

import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import distance, lift, transform


@dataclass
class Observation:
    image: np.ndarray
    mask: np.ndarray
    depth: np.ndarray
    k: np.ndarray
    features: tuple


def unchanged_camera_samples(view, warp):
    points, colors = view
    points = transform(points, warp)
    points.setflags(write=False)
    return points, colors


def matched_points(a, b, relative, descriptor_match):
    _, uv, da = a.features
    _, xy, db = b.features
    if min(len(uv),len(xy)) < 10:
        return None
    x,y = np.rint(uv).astype(int).T
    good = (a.mask[y,x]>0)&(a.depth[y,x]>0)
    raw = lift(uv,a.depth[y,x],a.k)
    predicted = transform(raw,relative)
    guess = (predicted[:,:2]/np.maximum(.01,predicted[:,2:])*b.k.diagonal()[:2]+b.k[:2,2]).astype(np.float32)
    if da is not None and db is not None:
        orig,dest=descriptor_match(da,db)
        guess[orig]=xy[dest]
    src,guess,raw=uv[good],guess[good],raw[good]
    if len(src)<10:
        return None
    opts=dict(winSize=(15,15),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    dst,fw,_=cv2.calcOpticalFlowPyrLK(a.image,b.image,src,guess.copy(),**opts)
    back,rv,_=cv2.calcOpticalFlowPyrLK(b.image,a.image,dst,src.copy(),**opts)
    u,v=np.rint(dst).astype(int).T
    h,w=b.mask.shape
    keep=(u>=0)&(v>=0)&(u<w)&(v<h)
    u,v=u.clip(0,w-1),v.clip(0,h-1)
    keep &= (fw.ravel()>0)&(rv.ravel()>0)&(np.linalg.norm(src-back,axis=1)<1)
    keep &= (b.mask[v,u]>0)&(b.depth[v,u]>0)
    raw,dst,z=raw[keep],dst[keep],b.depth[v[keep],u[keep]]
    if len(raw)<12:
        return None
    ok,r,t,inliers=cv2.solvePnPRansac(raw,dst,b.k,None,iterationsCount=100,
                                      reprojectionError=2.,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<12:
        return None
    ii=inliers.ravel()
    target=lift(dst,z,b.k)
    metric=np.linalg.norm(raw[ii]@cv2.Rodrigues(r)[0].T+t.ravel()-target[ii],axis=1)
    ii=ii[metric<.012]
    # One independent sample per target image cell enters the global objective.
    _,unique=np.unique(np.floor(dst[ii]/6),axis=0,return_index=True)
    ii=ii[unique]
    if len(ii)<12:
        return None
    return raw[ii],target[ii]


def jacobian(points, pivot, radius):
    count=len(points)
    out=cp.zeros((count,3,6),dtype=cp.float64)
    x,y,z=((points-pivot)/radius).T
    out[:,0,1],out[:,0,2]=z,-y
    out[:,1,0],out[:,1,2]=-z,x
    out[:,2,0],out[:,2,1]=y,-x
    out[:,:,3:]=cp.eye(3)
    return out


class CameraBundle:
    def __init__(self):
        self.frames=[]
        self.constraints=[]

    def add(self, tracker, obs, poses):
        i=len(self.frames)
        current=poses[-1]
        ranked=sorted(range(i),key=lambda j:distance(poses[j],current))
        near=[j for j in ranked if distance(poses[j],current)<1.2][:5]
        if i and 0 not in near:
            near.append(0)
        for j in near:
            a=self.frames[j]
            matched=matched_points(a,obs,current@np.linalg.inv(poses[j]),tracker.match_descriptors)
            if matched is None:
                continue
            src,dst=matched
            # The optical measurement is more precise transversely than along the depth ray.
            sigma=.75*np.hypot(np.median(src[:,2])/a.k[0,0],np.median(dst[:,2])/obs.k[0,0])
            rays=[p.mean(0)/np.linalg.norm(p.mean(0)) for p in matched]
            self.constraints.append((j,i,cp.asarray(src),cp.asarray(dst),sigma,rays))
        self.frames.append(obs)
        if i==0 or not self.constraints:
            return poses
        initial=np.linalg.inv(np.array(poses))
        cameras=initial.copy()
        xyz=lift(np.array([[obs.k[0,2],obs.k[1,2]]]),np.array([np.median(obs.depth[obs.mask>0])]),obs.k)
        if i==1:
            ys,xs=np.nonzero(self.frames[0].mask & (self.frames[0].depth>0))
            pts=lift(np.column_stack((xs,ys)),self.frames[0].depth[ys,xs],self.frames[0].k)
            self.center=np.median(transform(pts,initial[0]),axis=0)
            self.radius=max(.01,np.median(np.linalg.norm(transform(pts,initial[0])-self.center,axis=1)))
        elif not hasattr(self,'center'):
            self.center=transform(xyz,initial[-1])[0]
            self.radius=.05
        pivot=cp.asarray(self.center)
        for _ in range(3):
            normal=np.zeros((6*(i+1),6*(i+1)))
            rhs=np.zeros(6*(i+1))
            for j,k,src,dst,sigma,rays in self.constraints:
                cj,ck=cameras[j],cameras[k]
                a=src@cp.asarray(cj[:3,:3].T)+cp.asarray(cj[:3,3])
                b=dst@cp.asarray(ck[:3,:3].T)+cp.asarray(ck[:3,3])
                residual=a-b
                ray1,ray2=cj[:3,:3]@rays[0],ck[:3,:3]@rays[1]
                cov=np.eye(3)*(sigma**2+1e-6)+.004**2*(np.outer(ray1,ray1)+np.outer(ray2,ray2))
                whiten=cp.asarray(np.linalg.inv(np.linalg.cholesky(cov)))
                residual=residual@whiten.T
                design=cp.concatenate((whiten@jacobian(a,pivot,self.radius),
                                       -whiten@jacobian(b,pivot,self.radius),
                                       residual[:,:,None]),axis=2)
                weight=1/(1+cp.sum(residual**2,axis=1)/6)
                flat=(design*cp.sqrt(weight)[:,None,None]).reshape(-1,13)
                block=(flat.T@flat).get()
                ids=np.r_[6*j:6*j+6,6*k:6*k+6]
                normal[np.ix_(ids,ids)]+=block[:12,:12]
                rhs[ids]-=block[:12,12]
            # A prior on the total displacement keeps disconnected or weakly
            # observable camera directions near the original raw-view estimate.
            for j in range(1,i+1):
                cj=cameras[j]
                delta=initial[j]@np.linalg.inv(cj)
                prior=np.r_[cv2.Rodrigues(delta[:3,:3])[0].ravel()*self.radius,
                            delta[:3,:3]@self.center+delta[:3,3]-self.center]
                sl=slice(6*j,6*j+6)
                prec=np.diag([1/(self.radius*.12)**2]*3+[1/.008**2]*3)
                normal[sl,sl]+=prec
                rhs[sl]+=prec@prior
            steps=np.linalg.solve(normal[6:,6:],rhs[6:]).reshape(-1,6)
            for j,step in enumerate(steps,1):
                angle=step[:3]/self.radius
                gain=min(1.,.07/max(1e-10,np.linalg.norm(angle)),.008/max(1e-10,np.linalg.norm(step[3:])))
                rotation=cv2.Rodrigues(angle*gain)[0]
                change=np.eye(4)
                change[:3,:3]=rotation
                change[:3,3]=self.center+gain*step[3:]-rotation@self.center
                cameras[j]=change@cameras[j]
        return list(np.linalg.inv(cameras))


def adjust_tracker(tracker, pose, previous):
    img,mask,depth,k=tracker._bundle_crop
    obs=Observation(img,mask,depth,k,tracker.prepare_image(img,mask))
    poses=[v[0] for v in tracker.edges]
    updated=tracker.bundle.add(tracker,obs,poses)
    if len(poses)==1 or updated is poses:
        return pose
    warps=[np.linalg.inv(new)@old for new,old in zip(updated,poses)]
    times=[v[-1] for v in tracker.edges]
    def warp_at(index):
        return warps[min(range(len(times)),key=lambda i:abs(times[i]-index))]
    for i,(_,points,kind,index) in enumerate(tracker.edges):
        pts,kinds=unchanged_camera_samples((points,kind),warps[i])
        tracker.edges[i]=updated[i],pts,kinds,index
    views=set(tracker.views)
    if tracker.last is not None:
        views.add(tracker.last)
    for v in views:
        warp=warp_at(v.measurement_index)
        v.landmarks=transform(v.landmarks,warp)
        v.dense=unchanged_camera_samples(v.dense,warp)
        v.pose=v.pose@np.linalg.inv(warp)
    revised={}
    for anchor in [*tracker.bank,tracker.recent_match]:
        if anchor is None or id(anchor) in revised:
            continue
        warp=warp_at(anchor[-1]-1)
        revised[id(anchor)]=(*anchor[:4],anchor[4]@np.linalg.inv(warp),
                             unchanged_camera_samples(anchor[5],warp),anchor[-1])
    tracker.bank=[revised[id(a)] for a in tracker.bank]
    if tracker.recent_match is not None:
        tracker.recent_match=revised[id(tracker.recent_match)]
    new=updated[-1]
    prev=previous@np.linalg.inv(warp_at(tracker.frame_index-2))
    tracker.pose,tracker.velocity=new,new@np.linalg.inv(prev)
    return new
