"""Accept zero relative motion only when registered object appearance and range agree."""

import cv2
import numpy as np


class StationaryWitness:
    def __init__(self, frame, pose):
        self.pose = pose.copy()
        self.source = frame.evidence_hash
        self.bbox = cv2.boundingRect(np.asarray(frame.mask, np.uint8))
        x, y, width, height = self.bbox
        self.crop = np.s_[y:y+height, x:x+width]
        self.mask = np.asarray(frame.mask[self.crop], bool).copy()
        self.depth = frame.depth_mm[self.crop].copy()
        self.gray = cv2.cvtColor(frame.color_rgb[self.crop], cv2.COLOR_RGB2GRAY)
        inside = cv2.erode((self.mask & (self.depth > 0)).astype(np.uint8), np.ones((3,3),np.uint8))
        self.points = cv2.goodFeaturesToTrack(self.gray, 160, .01, 3, mask=inside)
        self.ready = self.points is not None and len(self.points) >= 24
        if self.ready:
            uv = self.points[:,0]
            self.cells = np.minimum(2, (uv[:,0]*3/width).astype(int)) + 3*np.minimum(2, (uv[:,1]*3/height).astype(int))
            self.ready = len(np.unique(self.cells)) >= 5

    def check(self, frame):
        if not self.ready:
            return None
        mask = np.asarray(frame.mask[self.crop], bool)
        overlap = mask & self.mask
        if overlap.sum() < .75 * max(self.mask.sum(), np.count_nonzero(frame.mask)):
            return None
        depth = frame.depth_mm[self.crop]
        common = overlap & (self.depth>0) & (depth>0)
        if common.sum() < max(40,.4*overlap.sum()):
            return None
        delta = np.abs(self.depth[common].astype(np.int32)-depth[common].astype(np.int32))
        if np.median(delta)>2 or np.percentile(delta,85)>5:
            return None
        gray = cv2.cvtColor(frame.color_rgb[self.crop], cv2.COLOR_RGB2GRAY)
        points = self.points[:,0]
        initial_uv = np.rint(points).astype(int)
        eligible = common[initial_uv[:,1],initial_uv[:,0]]
        if eligible.sum()<20:
            return None
        points, cells = points[eligible], self.cells[eligible]
        destination, valid, _ = cv2.calcOpticalFlowPyrLK(self.gray,gray,points,None,winSize=(15,15),maxLevel=2)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray,self.gray,destination,None,winSize=(15,15),maxLevel=2)
        stable = (valid.ravel()>0) & (reverse.ravel()>0) & (np.linalg.norm(back-points,axis=1)<.5)
        if stable.sum()<max(16,.8*len(points)) or len(np.unique(cells[stable]))<5:
            return None
        displacement = np.linalg.norm(destination[stable]-points[stable],axis=1)
        if np.percentile(displacement,90)>.45:
            return None
        # Repeated texture and occlusion can fool a small set of corners.
        # Independently verify the brightness pattern in several area samples.
        y,x=np.nonzero(common)
        cell=np.minimum(2,3*x//self.gray.shape[1])+3*np.minimum(2,3*y//self.gray.shape[0])
        supported=0
        for region in np.unique(cell):
            select=cell==region
            if select.sum()<16: continue
            a,b=self.gray[y[select],x[select]], gray[y[select],x[select]]
            if min(a.std(),b.std())<6: continue
            if np.corrcoef(a,b)[0,1]<.90: return None
            supported+=1
        if supported<5:
            return None
        return dict(method="verified_stationary_rgbd", source_hash=self.source,
                    target_hash=frame.evidence_hash, validated_object_regions=supported,
                    tracked_feature_count=int(stable.sum()),
                    flow_p90_px=float(np.percentile(displacement,90)),
                    median_range_difference_mm=float(np.median(delta)))
