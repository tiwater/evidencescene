"""Joint projective depth and intensity refinement against frozen observed views."""

import cv2
import numpy as np

from landmark_views import transform, lift


def appearance(gray):
    return cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)


def samples(gray, mask, depth, k, pose):
    y, x = np.nonzero(mask[::2, ::2])
    x, y = x * 2, y * 2
    z = depth[y, x]
    ok = (z > 0) & np.isfinite(z)
    uv = np.column_stack((x[ok], y[ok]))
    return transform(lift(uv, z[ok], k), np.linalg.inv(pose)), appearance(gray)[y[ok], x[ok]]


def direct(pose, views, gray, mask, depth, k):
    if not views:
        return pose
    src, ref = (np.concatenate(v) for v in zip(*views))
    intensity = appearance(gray)
    gy, gx = np.gradient(intensity)
    # Gradients of depth are used only on continuous foreground patches.
    dy, dx = np.gradient(depth)
    h,w = gray.shape
    for _ in range(5):
        pts = transform(src, pose)
        uv = pts[:,:2] / np.maximum(.01,pts[:,2:]) * k.diagonal()[:2] + k[:2,2]
        x,y = np.floor(uv).astype(int).T
        valid = (x >= 1) & (y >= 1) & (x < w-2) & (y < h-2)
        x,y = x.clip(1,w-3), y.clip(1,h-3)
        valid &= (mask[y,x] > 0) & (np.abs(pts[:,2]-depth[y,x]) < .016)
        valid &= (np.abs(dx[y,x]) < .01) & (np.abs(dy[y,x]) < .01)
        if valid.sum() < 30:
            break
        p, xy, x, y = pts[valid], uv[valid], x[valid], y[valid]
        ax, ay = (xy - np.column_stack((x,y))).T
        def interpolate(img):
            return ((1-ay)*((1-ax)*img[y,x]+ax*img[y,x+1])
                    + ay*((1-ax)*img[y+1,x]+ax*img[y+1,x+1]))
        residual_color = (interpolate(intensity)-ref[valid])/9
        residual_depth = (depth[y,x]+dx[y,x]*ax+dy[y,x]*ay-p[:,2])/.003
        center = p.mean(0)
        jacobians = []
        residuals = []
        for u,v,res,scale,is_depth in ((gx[y,x],gy[y,x],residual_color,9,False),
                                        (dx[y,x],dy[y,x],residual_depth,.003,True)):
            jx = u*k[0,0]/p[:,2]
            jy = v*k[1,1]/p[:,2]
            jz = -(jx*p[:,0]+jy*p[:,1])/p[:,2] - int(is_depth)
            grad = np.column_stack((jx,jy,jz))/scale
            jac = np.column_stack((np.cross(p-center,grad),grad))
            weight = 1/np.sqrt(1+res**2)
            jacobians.append(weight[:,None]*jac)
            residuals.append(weight*res)
        jac = np.vstack(jacobians)
        step = np.linalg.lstsq(jac,-np.concatenate(residuals),rcond=1e-8)[0]
        if np.linalg.norm(step[:3]) > .12 or np.linalg.norm(step[3:]) > .012:
            break
        rot = cv2.Rodrigues(step[:3])[0]
        delta = np.eye(4)
        delta[:3,:3],delta[:3,3] = rot,center+step[3:]-rot@center
        pose = delta @ pose
        if np.linalg.norm(step[:3]) < .0005 and np.linalg.norm(step[3:]) < .0001:
            break
    return pose


def recover_pose(last, velocity, image, mask, depth, k):
    """Seed translational capture from visible depth, then verify the raw view."""
    src, colors = last.dense
    y, x = np.nonzero(mask & (depth > 0))
    if len(src) < 30 or len(x) < 30:
        return None
    current = lift(np.column_stack((x,y)), depth[y,x], k)
    seed = velocity @ last.pose
    seed[:3,3] += np.median(current,axis=0) - np.median(transform(src,seed),axis=0)
    pose = direct(seed, [last.dense], image, mask, depth, k)
    pts = transform(src,pose)
    uv = pts[:,:2] / np.maximum(.01,pts[:,2:]) * k.diagonal()[:2] + k[:2,2]
    u,v = np.rint(uv).astype(int).T
    h,w = image.shape
    valid = (u>=0)&(v>=0)&(u<w)&(v<h)
    u,v = u.clip(0,w-1),v.clip(0,h-1)
    supported = valid & (mask[v,u]>0) & (np.abs(depth[v,u]-pts[:,2])<.008)
    supported &= np.abs(appearance(image)[v,u]-colors) < 18
    return pose if supported.sum() >= max(24,.45*len(src)) else None
