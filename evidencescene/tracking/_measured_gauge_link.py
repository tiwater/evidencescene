"""Verify a camera-to-camera link from first-view bearings and later measured depth."""
import cv2
import numpy as np

from ._multiview_registration import lift, transform


class FirstViewBearings:
    def __init__(self, frame):
        self.image = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        self.mask = np.asarray(frame.mask > 0, np.uint8)
        self.depth = frame.depth_mm
        self.intrinsics = frame.intrinsics.copy()
        self.source_hash = frame.evidence_hash
        corners = cv2.goodFeaturesToTrack(self.image, 400, .002, 3,
                                           mask=cv2.erode(self.mask,np.ones((3,3),np.uint8)))
        self.pixels = None if corners is None else corners[:,0]
        self.attempts = 0

    def link(self, frame):
        self.attempts += 1
        if self.pixels is None or len(self.pixels)<20:
            return None
        mask=np.asarray(frame.mask>0,np.uint8)
        z=frame.depth_mm*.001
        if np.count_nonzero(mask & (z>0)) < max(30,.25*mask.sum()):
            return None
        current=cv2.cvtColor(frame.color_rgb,cv2.COLOR_RGB2GRAY)
        src=self.pixels
        sxy=cv2.boundingRect(self.mask)
        txy=cv2.boundingRect(mask)
        shift=np.array(txy[:2])+np.array(txy[2:])*.5-np.array(sxy[:2])-np.array(sxy[2:])*.5
        guess=(src+shift).astype(np.float32)
        opts=dict(winSize=(19,19),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        dst,fw,_=cv2.calcOpticalFlowPyrLK(self.image,current,src,guess,**opts)
        reverse,rv,_=cv2.calcOpticalFlowPyrLK(current,self.image,dst,src.copy(),**opts)
        x,y=np.rint(dst).astype(int).T
        h,w=mask.shape
        ok=(x>=0)&(x<w)&(y>=0)&(y<h)
        x,y=x.clip(0,w-1),y.clip(0,h-1)
        ok &= (fw.ravel()>0)&(rv.ravel()>0)&(np.linalg.norm(reverse-src,axis=1)<.8)
        # Use true, locally continuous sensor depth for the metric link.
        low=cv2.erode(z,np.ones((3,3),np.uint8))
        high=cv2.dilate(z,np.ones((3,3),np.uint8))
        ok &= (mask[y,x]>0)&(low[y,x]>0)&((high[y,x]-low[y,x])<.012)
        src,dst,depth=src[ok],dst[ok],z[y[ok],x[ok]]
        if len(src)<20:
            return None
        points=lift(dst,depth,frame.intrinsics)
        cell=np.floor(src/8).astype(int)
        held=(cell[:,0]+2*cell[:,1])%4==0
        if (~held).sum()<12 or len(np.unique(cell[held],axis=0))<4:
            return None
        k=self.intrinsics
        ok,r,t,inliers=cv2.solvePnPRansac(points[~held],src[~held],k,None,
                iterationsCount=160,reprojectionError=1.7,flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers)<10:
            return None
        ids=np.flatnonzero(~held)[inliers.ravel()]
        r,t=cv2.solvePnPRefineLM(points[ids],src[ids],k,None,r,t)
        first_from_current=np.eye(4)
        first_from_current[:3,:3]=cv2.Rodrigues(r)[0]
        first_from_current[:3,3]=t.ravel()
        observed=transform(points,first_from_current)
        pixels=observed[:,:2]/np.maximum(observed[:,2:],.01)*k.diagonal()[:2]+k[:2,2]
        error=np.linalg.norm(pixels-src,axis=1)
        validated=held & (observed[:,2]>0) & (error<2.)
        if validated.sum()<max(4,.70*held.sum()) or np.median(error[held])>1.25:
            return None
        if len(np.unique(cell[validated],axis=0))<4:
            return None
        u,v=np.rint(src).astype(int).T
        real=self.depth[v,u]*.001
        known=(real>0)&(error<2.)
        if known.sum()>=6 and np.median(abs(observed[known,2]-real[known]))>.015:
            return None
        info=dict(method="held_out_bearings_with_later_measured_depth",
                  source_hash=self.source_hash,target_hash=frame.evidence_hash,
                  fit_inliers=len(ids),validation_points=int(held.sum()),
                  validated_points=int(validated.sum()),median_validation_px=float(np.median(error[held])))
        return np.linalg.inv(first_from_current),info
