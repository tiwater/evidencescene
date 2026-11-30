"""Experimental rotation constraints from bounded, observed 3-D line segments."""
import cv2
import numpy as np

from ._multiview_registration import lift


class LineDirections:
    def __init__(self):
        self.detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        self.anchors = []

    def observe(self, gray, mask, depth, k):
        lines = self.detector.detect(gray)[0]
        if lines is None:
            return []
        observed = []
        for segment in lines[:, 0, :].reshape(-1, 2, 2):
            length = np.linalg.norm(segment[1] - segment[0])
            if length < 12:
                continue
            pixels = np.linspace(*segment, max(8, int(length)))
            x, y = np.rint(pixels).astype(int).T
            x = x.clip(0, gray.shape[1]-1)
            y = y.clip(0, gray.shape[0]-1)
            valid = (mask[y,x] > 0) & (depth[y,x] > 0)
            if valid.mean() < 0.8:
                continue
            points = lift(pixels[valid], depth[y[valid], x[valid]], k)
            # Inverse depth is affine along a projected 3-D line. Reject segments
            # whose two ends do not explain the intermediate depth observations.
            span = max(1, len(points)//4)
            left, right = np.median(points[:span], axis=0), np.median(points[-span:], axis=0)
            axis = right - left
            size = np.linalg.norm(axis)
            if size < 0.015:
                continue
            axis /= size
            valid = np.linalg.norm(np.cross(points-left, axis), axis=1) < 0.003
            if valid.mean() < 0.8:
                continue
            pts = points[valid]
            center = pts.mean(0)
            _, _, basis = np.linalg.svd(pts-center, full_matrices=False)
            observed.append((center, basis[0], size))
        return observed

    def refine(self, pose, gray, mask, depth, k):
        measured = self.observe(gray, mask, depth, k)
        if not measured:
            return pose
        r, t = pose[:3,:3], pose[:3,3]
        options = []
        for j, (pos, direction, size) in enumerate(self.anchors):
            p, axis = r@pos+t, r@direction
            for i,(center, ray, span) in enumerate(measured):
                delta = center-p
                signed = ray@axis
                if abs(signed) < np.cos(0.20) or abs(delta@axis) > (size+span)/2:
                    continue
                offset = np.linalg.norm(delta - axis*(delta@axis))
                if offset < 0.008:
                    cost = offset + (1-abs(signed))*min(size,span)
                    options.append((cost,i,j,axis,np.copysign(1,signed)*ray))
        used, matched, jac, rhs = set(),set(),[],[]
        for _,i,j,axis,ray in sorted(options,key=lambda x:x[0]):
            if i in used or j in matched:
                continue
            used.add(i);matched.add(j)
            jac.append(np.eye(3)-np.outer(axis,axis));rhs.append(np.cross(axis,ray))
        if len(jac) >= 2:
            step = np.linalg.lstsq(np.vstack(jac),np.concatenate(rhs),rcond=0.15)[0]
            rot = cv2.Rodrigues(step*min(0.5,0.035/max(np.linalg.norm(step),1e-10)))[0]
            pivot = np.mean([measured[i][0] for i in sorted(used)],axis=0)
            pose = pose.copy()
            pose[:3,:3] = rot@r
            pose[:3,3] = pivot+rot@(t-pivot)
            r,t = pose[:3,:3],pose[:3,3]
        for i,(center,ray,size) in sorted(enumerate(measured),key=lambda x:-x[1][2]):
            if len(self.anchors)>=128:break
            if i not in used:
                self.anchors.append((r.T@(center-t),r.T@ray,size))
        return pose
