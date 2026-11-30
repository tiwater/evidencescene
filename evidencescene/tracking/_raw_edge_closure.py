"""Revise edge anchors with bidirectional RGB-D registrations between their raw views."""
import cv2
import numpy as np

from ._multiview_registration import distance, samples, transform


def overlap(source, target, pose):
    points, color = source
    image, mask, depth, k = target
    q = transform(points, pose)
    uv = q[:,:2] / np.maximum(.001, q[:,2:]) * k.diagonal()[:2] + k[:2,2]
    x, y = np.rint(uv).astype(int).T
    h,w = mask.shape
    valid = (x>=0)&(x<w)&(y>=0)&(y<h)&(q[:,2]>.01)
    x,y = x.clip(0,w-1),y.clip(0,h-1)
    valid &= (mask[y,x]>0)&(np.abs(depth[y,x]-q[:,2])<.008)
    valid &= np.abs(image[y,x].astype(float)-color)<18
    cells = len(np.unique(np.floor(uv[valid]/10), axis=0))
    return valid.mean(), cells


class RawEdgeClosure:
    def __init__(self):
        self.raw = []
        self.dense = []
        self.poses = []
        self.initial = []
        self.links = []

    def add(self, pose, image, mask, depth, k, refine):
        target = image, mask, depth, k
        cloud = samples(image,mask,depth,k,np.eye(4))
        i = len(self.raw)
        candidates = [j for j in range(i) if distance(pose,self.poses[j])<.7]
        near = sorted(candidates, key=lambda j:distance(self.poses[j],pose))[:4]
        if candidates and candidates[0] not in near:
            near.append(candidates[0])
        for j in near:
            source = self.dense[j]
            if min(len(source[0]),len(cloud[0]))<40:
                continue
            relative = pose @ np.linalg.inv(self.poses[j])
            forward = refine(relative,[source],*target)
            reverse = refine(np.linalg.inv(relative),[cloud],*self.raw[j])
            cycle = reverse @ forward
            center = source[0].mean(0)[None,:]
            if distance(cycle,np.eye(4)) > .045 or np.linalg.norm(transform(center,cycle)-center)>.004:
                continue
            a, ca = overlap(source,target,forward)
            b, cb = overlap(cloud,self.raw[j],reverse)
            if min(a,b)<.35 or min(ca,cb)<8:
                continue
            self.links.append((j,i,forward,min(a,b)*min(ca,cb,64)))
        self.raw.append(target)
        self.dense.append(cloud)
        self.poses.append(pose.copy())
        self.initial.append(pose.copy())
        if self.links:
            self.relax()
        return self.poses[-1]

    def relax(self):
        pivot = np.median(self.dense[0][0],axis=0)
        for _ in range(6):
            neighbors = [[(initial, 2.)] for initial in self.initial]
            for a,b,relative,weight in self.links:
                neighbors[b].append((relative @ self.poses[a], weight))
                neighbors[a].append((np.linalg.inv(relative) @ self.poses[b], weight))
            for i in range(1,len(self.poses)):
                pose = self.poses[i]
                center = pose[:3,:3] @ pivot + pose[:3,3]
                total, step = 0., np.zeros(6)
                for candidate, weight in neighbors[i]:
                    rot = cv2.Rodrigues(candidate[:3,:3] @ pose[:3,:3].T)[0].ravel()
                    translation = candidate[:3,:3] @ pivot + candidate[:3,3] - center
                    weight /= max(1., np.linalg.norm(rot)/.055, np.linalg.norm(translation)/.004)
                    step += weight*np.r_[rot,translation]
                    total += weight
                step *= .65/total
                new = pose.copy()
                new[:3,:3] = cv2.Rodrigues(step[:3])[0] @ pose[:3,:3]
                new[:3,3] = center + step[3:] - new[:3,:3] @ pivot
                self.poses[i] = new
