"""Use measured planar rectangles as initialization hypotheses for rigid registration."""
import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import lift


def measured_points(frame):
    mask = cv2.erode(np.uint8(frame.mask), np.ones((3, 3), np.uint8))
    depth = frame.depth_mm
    y, x = np.nonzero((mask > 0) & (depth > 0))
    if len(y) < 80:
        return None
    z = depth[y, x] * .001
    center = np.median(z)
    use = np.abs(z-center) < max(.07, 5*np.median(np.abs(z-center)))
    y, x, z = y[use], x[use], z[use]
    if len(x) < 80:
        return None
    stride = max(1, len(x)//2500)
    x, y, z = x[::stride], y[::stride], z[::stride]
    cells = np.column_stack((x//5, y//5))
    held = (cells[:, 0]+2*cells[:, 1]) % 3 == 0
    return lift(np.column_stack((x, y)), z, frame.intrinsics), cells, held


def planes(points):
    result = []
    remaining = points
    rng = np.random.default_rng(0)
    for _ in range(3):
        if len(remaining) < 36:
            break
        ids = rng.integers(len(remaining), size=(128, 3))
        a, b, c = remaining[ids].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        lengths = np.linalg.norm(normal, axis=1)
        use = lengths > .00005
        if not use.any():
            break
        normal = normal[use]/lengths[use, None]
        offset = np.sum(normal*a[use], axis=1)
        device = cp.asarray(remaining, dtype=cp.float32)
        gaps = cp.abs(device @ cp.asarray(normal.T, dtype=cp.float32)-cp.asarray(offset,dtype=cp.float32))
        best = int(cp.argmax((gaps < .0025).sum(0)))
        supported = gaps[:, best].get() < .0025
        if supported.sum() < max(32, .09*len(points)):
            break
        surface = remaining[supported]
        center = np.median(surface, axis=0)
        _, singular, axes = np.linalg.svd(surface-center, full_matrices=False)
        if singular[1]/np.sqrt(len(surface)) < .005:
            break
        n = axes[-1] if axes[-1]@center<0 else -axes[-1]
        result.append((n, center, surface))
        remaining = remaining[abs((remaining-center)@n) > .004]
    return result


def rectangles(frame):
    observed = measured_points(frame)
    if observed is None:
        return []
    points, cells, held = observed
    facets = []
    for n, center, patch in planes(points[~held]):
        # Recover actual boundary directions in the plane, with a separate
        # validation of the plane equation on untouched depth measurements.
        _, _, axes = np.linalg.svd(patch-center, full_matrices=False)
        uv = np.float32((patch-center) @ axes[:2].T)
        # Ignore isolated points belonging to other coplanar background surfaces.
        lo, hi = np.percentile(uv, [1,99], axis=0)
        trim = np.all((uv >= lo) & (uv <= hi), axis=1)
        hull = cv2.convexHull(uv[trim])
        rec = cv2.minAreaRect(hull)
        w,h = rec[1]
        if min(w,h)<.010 or cv2.contourArea(hull)<.70*w*h:
            continue
        corners = cv2.boxPoints(rec)
        v=(corners[1]-corners[0]) @ axes[:2]
        v/=np.linalg.norm(v)
        basis = np.column_stack((v,np.cross(n,v),n))
        center = center + np.asarray(rec[0])@axes[:2]
        local = (patch-center)@basis
        dim = np.percentile(local[:,:2],98,axis=0)-np.percentile(local[:,:2],2,axis=0)
        test = (points[held]-center)@basis
        good = (abs(test[:,2])<.004)&np.all(abs(test[:,:2])<dim*.55,axis=1)
        if good.sum()<12 or len(np.unique(cells[held][good],axis=0))<4:
            continue
        facets.append((center,basis,dim,len(patch)))
    return facets


def face_link(anchors, current, seed):
    poses = []
    for i,(ca,A,sa,_) in enumerate(anchors):
        for j,(cb,B,sb,_) in enumerate(current):
            for quarter in range(4):
                angle=quarter*np.pi/2
                turn=cv2.Rodrigues(np.array([0,0,angle]))[0]
                shape=sa[::-1] if quarter%2 else sa
                length_error=np.linalg.norm(np.log(shape/sb))
                if length_error>.36:
                    continue
                R=B@turn@A.T;pose=np.eye(4);pose[:3,:3]=R
                pose[:3,3]=cb-R@ca
                rotation=np.arccos(np.clip((np.trace(R.T@seed[:3,:3])-1)/2,-1,1))
                shift=np.linalg.norm(seed[:3,:3]@ca+seed[:3,3]-cb)
                if rotation<.85 and shift<.06:
                    poses.append((float(rotation+shift/.06+length_error),i,j,pose))
    poses.sort(key=lambda item:item[0])
    return poses[0][3] if poses else None
