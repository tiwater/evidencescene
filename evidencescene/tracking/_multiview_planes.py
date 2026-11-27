"""Constrain pose by observed planar facets retained in the initial camera gauge."""

import cv2
import numpy as np


def observed_planes(mask, depth, intrinsics, seed):
    """Fit a bounded number of planes from the current registered foreground."""
    y, x = np.nonzero((mask > 0) & (depth > 0))
    if len(x) < 100:
        return []
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(x), min(len(x), 1600), replace=False)
    pixels = np.column_stack((x[indices], y[indices]))
    xy = (pixels - intrinsics[:2, 2]) / intrinsics.diagonal()[:2]
    points = (
        np.column_stack((xy, np.ones(len(xy)))) * depth[y[indices], x[indices], None]
    )
    minimum = max(80, len(points) * 0.075)
    planes = []
    for _ in range(4):
        if len(points) < minimum:
            break
        a, b, c = points[rng.integers(0, len(points), (3, 80))]
        normals = np.cross(b - a, c - a)
        sizes = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(sizes[:, None], 1e-10)
        inliers = np.abs(points @ normals.T - (normals * a).sum(1)) < 0.003
        votes = inliers.sum(0)
        votes[sizes < 1e-5] = 0
        best = np.argmax(votes)
        if votes[best] < minimum:
            break
        support = points[inliers[:, best]]
        center = support.mean(0)
        _, singular, axes = np.linalg.svd(support - center, full_matrices=False)
        if (
            singular[1] / np.sqrt(len(support)) > 0.009
            and singular[2] / singular[1] < 0.16
        ):
            normal = axes[-1]
            planes.append((-normal if normal @ center > 0 else normal, center))
        points = points[~inliers[:, best]]
    return planes


class PlaneConstraints:
    def __init__(self):
        self.facets = []

    def refine(self,pose,mask,depth,k,index,matches):
        measured=observed_planes(mask,depth,k,index)
        if not measured:return pose
        r,t=pose[:3,:3],pose[:3,3]
        predicted=[(r@n,r@c+t) for n,c in self.facets]
        fits=[];new=[]
        if matches is not None:
            xyz,uv,z=matches
            q=np.c_[(uv-k[:2,2])/k.diagonal()[:2],np.ones(len(z))]*z[:,None]
            p=xyz@r.T+t
            good=(np.linalg.norm(p-q,axis=1)<.008)
            p,q=p[good],q[good]
        else:p=q=np.empty((0,3))
        for n,c in measured:
            eligible=[]
            near=np.abs((q-c)@n)<.003
            for normal,center in predicted:
                a=normal@n
                if a<.97 or abs((c-center)@n)>.010:continue
                keep=near&(np.abs((p-center)@normal)<.003)
                if keep.sum()<5:continue
                group=p[keep];s=np.linalg.svd(group-group.mean(axis=0),compute_uv=False)
                if s[1]/np.sqrt(len(group))<.003:continue
                eligible.append((int(keep.sum()),float(a),normal))
            if eligible:fits.append((max(eligible,key=lambda v:v[:2])[2],n,c))
            elif all(abs(n@normal)<.94 or abs((c-center)@n)>.025 for normal,center in predicted):new.append((n,c))
        if fits:
            J=np.vstack([np.eye(3)-np.outer(n,n) for n,_,_ in fits])
            rhs=np.concatenate([np.cross(n,target) for n,target,_ in fits])
            dx=np.linalg.lstsq(J,rhs,rcond=.1)[0]
            rotation=cv2.Rodrigues(dx*min(.35,.025/max(np.linalg.norm(dx),1e-10)))[0]
            pivot=np.mean([c for _,_,c in fits],axis=0)
            pose=pose.copy();pose[:3,:3]=rotation@r;pose[:3,3]=pivot+rotation@(t-pivot)
            r,t=pose[:3,:3],pose[:3,3]
        self.facets.extend((r.T@n,r.T@(c-t)) for n,c in new[:16-len(self.facets)])
        return pose
