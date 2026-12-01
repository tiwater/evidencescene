"""Test a background motion estimate against independent object observations."""

import cv2
import numpy as np

from ._multiview_registration import lift, transform


def image_points(points, intrinsics):
    return points[:, :2] / np.maximum(points[:, 2:], .01) * intrinsics.diagonal()[:2] + intrinsics[:2, 2]


class SceneMotionLink:
    def __init__(self, frame, *, cuda=False):
        self.cuda = cuda
        self.gpu_descriptors = None
        self.intrinsics = frame.intrinsics.copy()
        self.first_gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        self.first_mask = np.asarray(frame.mask > 0, np.uint8)
        self.first_depth = frame.depth_mm
        self.evidence = frame.evidence_hash
        self.sift = cv2.SIFT_create(nfeatures=1600)
        self.points, self.descriptors = self.background(self.first_gray, self.first_mask)

    def background(self, gray, mask):
        keep = 1 - cv2.dilate(mask, np.ones((9, 9), np.uint8))
        keypoints, descriptors = self.sift.detectAndCompute(gray, keep)
        return np.array([key.pt for key in keypoints], np.float32).reshape(-1, 2), descriptors

    def estimate_background(self, frame):
        gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        mask = np.asarray(frame.mask > 0, np.uint8)
        points, desc = self.background(gray, mask)
        return self.estimate_from_features(frame, gray, mask, points, desc)

    def estimate_from_features(self, frame, gray, mask, points, desc):
        if desc is None or self.descriptors is None or min(len(desc),len(self.descriptors)) < 24:
            return None
        if self.cuda:
            import cupy as cp
            from ._sift_background_matches import cuda_sift_pairs

            if self.gpu_descriptors is None:
                self.gpu_descriptors = cp.asarray(self.descriptors)
            current_ids, reference_ids = cuda_sift_pairs(desc, self.gpu_descriptors)
        else:
            matcher = cv2.BFMatcher()
            pairs = matcher.knnMatch(desc, self.descriptors, k=2)
            reverse = {m.queryIdx: m.trainIdx for m in matcher.match(self.descriptors, desc)}
            pairs = [a for a,b in pairs if a.distance < .75*b.distance and reverse[a.trainIdx] == a.queryIdx]
            current_ids = [m.queryIdx for m in pairs]
            reference_ids = [m.trainIdx for m in pairs]
        if len(current_ids) < 24:
            return None
        first = self.points[reference_ids]
        now = points[current_ids]
        x,y = np.rint(now).astype(int).T
        z = frame.depth_mm[y,x] * .001
        good = z > 0
        first,now,z = first[good],now[good],z[good]
        if len(first) < 24:
            return None
        xyz = lift(now,z,self.intrinsics)
        cells = np.floor(first/32).astype(int)
        held = (cells[:,0] + 2*cells[:,1]) % 4 == 0
        if (~held).sum() < 15 or len(np.unique(cells[held],axis=0)) < 5:
            return None
        ok,r,t,inliers = cv2.solvePnPRansac(xyz[~held],first[~held],self.intrinsics,None,
            iterationsCount=160,reprojectionError=2.,flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers)<12:
            return None
        selected = np.flatnonzero(~held)[inliers.ravel()]
        r,t = cv2.solvePnPRefineLM(xyz[selected],first[selected],self.intrinsics,None,r,t)
        first_from_now = np.eye(4)
        first_from_now[:3,:3] = cv2.Rodrigues(r)[0]
        first_from_now[:3,3] = t.ravel()
        check = transform(xyz[held], first_from_now)
        errors = np.linalg.norm(image_points(check,self.intrinsics)-first[held],axis=1)
        valid = (check[:,2] > 0) & (errors < 2.)
        if valid.mean() < .7 or len(np.unique(cells[held][valid],axis=0)) < 5:
            return None
        return first_from_now, gray, mask, dict(
            fit_inliers=len(selected), background_validation_inliers=int(valid.sum())
        )

    def estimate(self, frame):
        background = self.estimate_background(frame)
        if background is None:
            return None
        return self.link_target(frame, background)

    def link_target(self, frame, background):
        first_from_now, gray, mask, evidence = background
        object_support = self.verify_target(gray, mask, frame.depth_mm, first_from_now)
        if object_support is None:
            return None
        return np.linalg.inv(first_from_now), dict(method="background_motion_verified_on_target",
            source_hash=self.evidence,target_hash=frame.evidence_hash,**evidence,**object_support)

    def verify_target(self, gray, mask, depth_mm, pose):
        interior = cv2.erode(mask, np.ones((3,3),np.uint8)) > 0
        y,x = np.nonzero(interior & (depth_mm>0))
        if len(x) < 64:
            return None
        indices = np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int)
        x,y = x[indices], y[indices]
        now = np.column_stack((x,y))
        xyz = transform(lift(now, depth_mm[y,x]*.001, self.intrinsics), pose)
        uv = image_points(xyz,self.intrinsics)
        h,w = mask.shape
        i,j = np.rint(uv).astype(int).T
        inside = (xyz[:,2] > 0) & (i>=0)&(i<w)&(j>=0)&(j<h)
        i,j = np.clip(i,0,w-1), np.clip(j,0,h-1)
        inside &= self.first_mask[j,i]>0
        if inside.mean() < .85:
            return None
        i,j,x,y,xyz = i[inside],j[inside],x[inside],y[inside],xyz[inside]
        real = self.first_depth[j,i]*.001
        if np.count_nonzero(real) >= 12 and np.median(abs(xyz[real>0,2]-real[real>0])) > .015:
            return None
        # Validate agreement in several target regions under local exposure
        # changes. Constant or repetitively matched patches cannot vote alone.
        left,top,width,height = cv2.boundingRect(self.first_mask)
        cell = 3*np.minimum(2,3*(j-top)//height) + np.minimum(2,3*(i-left)//width)
        correlations = []
        for group in np.unique(cell):
            select = cell == group
            if select.sum() < 12:
                continue
            previous = self.first_gray[j[select],i[select]].astype(float)
            current = gray[y[select],x[select]].astype(float)
            if min(previous.std(),current.std()) >= 6:
                correlations.append(float(np.corrcoef(previous,current)[0,1]))
        if len(correlations)<4 or np.median(correlations)<.75 or np.mean(np.array(correlations)>.5)<.75:
            return None
        return dict(target_sample_count=len(x), target_mask_support=float(inside.mean()),
                    target_photometric_regions=len(correlations),target_median_correlation=float(np.median(correlations)))
