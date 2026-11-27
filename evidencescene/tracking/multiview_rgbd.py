"""Register multiple raw RGB-D views to canonical landmarks using sparse optical flow."""

from dataclasses import dataclass
from copy import deepcopy

import cv2
import numpy as np


@dataclass(eq=False)
class View:
    image: np.ndarray
    pixels: np.ndarray
    landmarks: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray | None = None
    raw: tuple | None = None
    dense: tuple | None = None


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def lift(uv, depth, k):
    return (
        np.column_stack(((uv - k[:2, 2]) / k.diagonal()[:2], np.ones(len(uv))))
        * depth[:, None]
    )


def rigid(src, dst):
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r, b - r @ a
    return pose


def distance(a, b):
    return np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))


class LandmarkViews:
    def __init__(self, refine=False, recover=False, relocalize=False, adaptive=False, conditioned=False, temporal=False, photometric=False, local_window=False, foreground=False, crop=False):
        self.crop = crop
        self.foreground = foreground
        self.local_window = local_window
        self.photometric = photometric
        self.frame_index = 0
        self.temporal = temporal
        self.recent = None
        self.steps = 0
        self.conditioned = conditioned
        self.adaptive = adaptive
        self.relocalize = relocalize
        self.feature_bank = {}
        self.recover = recover
        self.refine = refine
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.views = []
        self.last = None
        self.pose = np.eye(4)
        self.velocity = np.eye(4)

    def make_view(self, image, mask, depth, k, pose):
        corners = cv2.goodFeaturesToTrack(image, 200, 0.004, 4, mask=mask)
        if corners is None:
            return None
        uv = corners[:, 0]
        x, y = np.rint(uv).astype(int).T
        z = depth[y, x]
        keep = (z > 0) & np.isfinite(z)
        if keep.sum() < 6:
            return None
        xyz = lift(uv[keep], z[keep], k)
        view = View(image, uv[keep], transform(xyz, np.linalg.inv(pose)), pose)
        view.intrinsics = k.copy()
        if self.refine:
            view.dense = samples(image, mask, depth, k, pose)
            view.raw = (image, mask, depth)
        return view

    def matches(self, view, prediction, image, mask, depth, k):
        src = view.pixels
        xyz = transform(view.landmarks, prediction)
        guess = (
            xyz[:, :2] / np.maximum(0.01, xyz[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        ).astype(np.float32)
        opts = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        dst, forward, _ = cv2.calcOpticalFlowPyrLK(
            view.image, image, src, guess, **opts
        )
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(
            image, view.image, dst, src.copy(), **opts
        )
        x, y = np.rint(dst).astype(int).T
        valid = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
        x, y = x.clip(0, image.shape[1] - 1), y.clip(0, image.shape[0] - 1)
        valid &= (
            (forward.ravel() > 0)
            & (reverse.ravel() > 0)
            & (np.linalg.norm(back - src, axis=1) < 1.2)
        )
        valid &= (mask[y, x] > 0) & (depth[y, x] > 0)
        return view.landmarks[valid], dst[valid], depth[y[valid], x[valid]]

    def update(self, frame):
        self.frame_index += 1
        image = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        depth = frame.depth_mm * 0.001
        mask = cv2.erode((frame.mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
        if self.adaptive:
            raw_mask = (frame.mask > 0).astype(np.uint8)
            if np.count_nonzero(mask) < .65*np.count_nonzero(raw_mask):
                mask = cv2.erode(raw_mask,np.ones((3,3),np.uint8))
        if self.conditioned:
            mask, depth = supported_depth(frame.mask,depth)
        if self.foreground:
            mask, depth = isolate_depth_layer(mask,depth)
        k = frame.intrinsics
        if self.crop:
            if np.count_nonzero(mask)<12:
                self.velocity=np.eye(4)
                return None
            image,mask,depth,k = calibrated_crop(image,mask,depth,k)
        if self.last is None:
            self.last = self.make_view(image, mask, depth, k, self.pose)
            if self.last is None:
                return None
            self.views.append(self.last)
            return self.pose
        prediction = self.velocity @ self.pose
        ranked = sorted(self.views, key=lambda v: distance(v.pose, prediction))
        selected = [self.last] + [
            v
            for v in ranked[:3]
            if v is not self.last and distance(v.pose, prediction) < 0.85
        ]
        if self.local_window:
            selected = [self.last]
            if self.recent is not None and self.recent is not self.last:
                selected.append(self.recent)
        matches = [self.matches(v, prediction, image, mask, depth, k) for v in selected]
        if self.temporal:
            local = self._fit(*matches[0],k)
            if local is not None:
                if self.recent is not None and self.recent not in selected:
                    selected.append(self.recent)
                    matches.append(self.matches(self.recent,local,image,mask,depth,k))
                kept_views, kept_matches = [selected[0]], [matches[0]]
                for v, m in zip(selected[1:],matches[1:]):
                    obj, pixels, depths = m
                    if len(obj)<8:
                        continue
                    projected = transform(obj,local)
                    predicted_uv = projected[:,:2]/projected[:,2:] * k.diagonal()[:2]+k[:2,2]
                    ok = (np.linalg.norm(predicted_uv-pixels,axis=1)<2.0) & (np.abs(projected[:,2]-depths)<.007)
                    if ok.sum() >= max(8,len(obj)*.55):
                        kept_views.append(v)
                        kept_matches.append(tuple(values[ok] for values in m))
                selected,matches = kept_views,kept_matches
        src, uv, z = (np.concatenate(a) for a in zip(*matches))
        pose = self._fit(src, uv, z, k)
        if self.refine and pose is None:
            delta = register(self.last.raw, (image, mask, depth), k, self.flow, self.last.intrinsics)
            if delta is not None:
                pose = delta @ self.last.pose
        if self.recover and pose is None:
            pose = recover_pose(self.last, self.velocity, image, mask, depth, k)
        if self.adaptive and pose is None:
            view = self.last
            y,x = np.nonzero((mask>0)&(depth>0))
            if len(x) >= 24:
                center = np.median(lift(np.column_stack((x,y)),depth[y,x],k),axis=0)
                seed = prediction.copy()
                seed[:3,3] += center-np.median(transform(view.dense[0],seed),axis=0)
                source, dest_uv, dest_z = self.matches(view,seed,image,mask,depth,k)
                pose = self._fit(source,dest_uv,dest_z,k)
                if pose is None and len(source)>=5:
                    proposal = rigid(source,lift(dest_uv,dest_z,k))
                    if correspondence_support(view,proposal,image,mask,depth,k)>.5:
                        pose = proposal
        if pose is None and self.relocalize:
            result = self.find_view(image, mask, depth, k)
            if result is not None:
                pose, matched = result
                selected = [matched]
        if pose is None:
            self.velocity = np.eye(4)
            return None
        if self.refine:
            pose = direct(pose, [v.dense for v in selected], image, mask, depth, k)
        if self.photometric:
            if self.frame_index%6==0:
                result = self.find_view(image,mask,depth,k)
                if result is not None:
                    candidate, ref = result
                    corrected=direct(candidate,[ref.dense],image,mask,depth,k)
                    if correspondence_support(ref,corrected,image,mask,depth,k) > correspondence_support(ref,pose,image,mask,depth,k)+.05:
                        pose=corrected
        if self.adaptive:
            # Older independent views can correct gradual drift even when the
            # last frame still tracks. Verify each correction in raw RGB-D.
            for view in self.views:
                if distance(view.pose,pose) > .52:
                    continue
                initial_support = correspondence_support(view,pose,image,mask,depth,k)
                if initial_support < .45:
                    continue
                corrected = direct(pose,[view.dense],image,mask,depth,k)
                if correspondence_support(view,corrected,image,mask,depth,k) >= initial_support:
                    pose=corrected
                    break
        self.velocity = pose @ np.linalg.inv(self.pose)
        self.pose = pose
        view = self.make_view(image, mask, depth, k, pose)
        if view is not None:
            if self.temporal or self.local_window:
                if self.recent is None or self.steps%6==0:
                    self.recent = view
                self.steps+=1
            self.last = view
            if (
                min(distance(v.pose, pose) for v in self.views) > 0.18
                and len(self.views) < 48
            ):
                self.views.append(view)
        return pose

    def find_view(self, image, mask, depth, k):
        """Relocalize against immutable views without a motion prediction."""
        target_uv, target_desc = descriptors(image, mask)
        if target_desc is None or len(target_uv) < 8:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        candidates = []
        for view in self.views:
            if view not in self.feature_bank:
                _, binary, z = view.raw
                uv, desc = descriptors(view.image, binary)
                if desc is None:
                    self.feature_bank[view] = (None, None)
                else:
                    x, y = np.rint(uv).astype(int).T
                    ok = z[y,x] > 0
                    model = transform(lift(uv[ok], z[y[ok],x[ok]], k), np.linalg.inv(view.pose))
                    self.feature_bank[view] = model, desc[ok]
            model, desc = self.feature_bank[view]
            if desc is None or len(desc) < 8:
                continue
            pairs = matcher.knnMatch(desc, target_desc, k=2)
            good = [a for a,b in pairs if a.distance < .78*b.distance]
            if len(good) < 8:
                continue
            # Enforce one match per observed corner.
            good.sort(key=lambda m:m.distance)
            unique = {m.trainIdx:m for m in reversed(good)}
            matches = list(unique.values())
            source = model[[m.queryIdx for m in matches]]
            observed = target_uv[[m.trainIdx for m in matches]]
            x, y = np.rint(observed).astype(int).T
            valid = depth[y,x]>0
            source, observed, z = source[valid], observed[valid], depth[y[valid],x[valid]]
            pose = self._fit(source,observed,z,k)
            if pose is None:
                continue
            good3d = np.linalg.norm(transform(source,pose)-lift(observed,z,k),axis=1)<.007
            if good3d.sum() < 8:
                continue
            supported = correspondence_support(view,pose,image,mask,depth,k)
            if supported > .32:
                candidates.append((supported*good3d.sum(),pose,view))
        if candidates:
            _,pose,view = max(candidates,key=lambda item:item[0])
            return pose,view
        return None

    def _fit(self, src, uv, z, k):
        if len(src) < 8:
            return None
        ok, r, t, inliers = cv2.solvePnPRansac(
            src,
            uv,
            k,
            None,
            iterationsCount=120,
            reprojectionError=2.5,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 8:
            return None
        dst = lift(uv, z, k)
        keep = inliers.ravel()
        # Depth rejects features that crossed an occluding boundary. Estimate the
        # translation and rotation together using only locally supported pairs.
        residual = np.linalg.norm(
            src[keep] @ cv2.Rodrigues(r)[0].T + t.ravel() - dst[keep], axis=1
        )
        keep = keep[residual <= max(0.009, np.median(residual) + 0.004)]
        if len(keep) < 8:
            return None
        pose = rigid(src[keep], dst[keep])
        for cutoff in (0.012, 0.007):
            err = np.linalg.norm(transform(src, pose) - dst, axis=1)
            keep = np.flatnonzero(err < cutoff)
            if len(keep) < 8:
                return None
            pose = rigid(src[keep], dst[keep])
        if self.photometric:
            pose=refine_correspondences(pose,src[keep],uv[keep],z[keep],k)
        return pose


def refine_correspondences(pose, src, uv, z, k):
    """Weight subpixel image motion separately from noisier optical depth."""
    for _ in range(4):
        pts=transform(src,pose)
        center=pts.mean(0)
        xy=pts[:,:2]/pts[:,2:]
        error=xy*k.diagonal()[:2]+k[:2,2]-uv
        residual=np.column_stack((error/.6,(pts[:,2]-z)/.004))
        derivatives=np.zeros((len(pts),3,3))
        derivatives[:,0,0]=k[0,0]/(.6*pts[:,2])
        derivatives[:,1,1]=k[1,1]/(.6*pts[:,2])
        derivatives[:,0,2]=-xy[:,0]*derivatives[:,0,0]
        derivatives[:,1,2]=-xy[:,1]*derivatives[:,1,1]
        derivatives[:,2,2]=1/.004
        jac=np.concatenate((np.cross((pts-center)[:,None,:],derivatives),derivatives),axis=2)
        weights=(1+np.sum(residual**2,axis=1)/4)**(-.5)
        step=np.linalg.lstsq((jac*weights[:,None,None]).reshape(-1,6),-(residual*weights[:,None]).ravel(),rcond=1e-8)[0]
        rot=cv2.Rodrigues(step[:3])[0]
        delta=np.eye(4)
        delta[:3,:3],delta[:3,3]=rot,center+step[3:]-rot@center
        pose=delta@pose
        if np.linalg.norm(step[:3])<.0005:
            break
    return pose


def calibrated_crop(image,mask,depth,k):
    """Resample an object ROI while retaining its own metric camera calibration."""
    x,y,w,h = cv2.boundingRect(mask)
    scale = min(4.,144/max(w,h))
    size = 176
    matrix = np.array([[scale,0,size/2-(x+w/2)*scale],[0,scale,size/2-(y+h/2)*scale]])
    grid = (size,size)
    gray = cv2.warpAffine(image,matrix,grid,flags=cv2.INTER_CUBIC)
    support = cv2.warpAffine(mask,matrix,grid,flags=cv2.INTER_NEAREST)
    z = cv2.warpAffine(depth.astype(np.float32),matrix,grid,flags=cv2.INTER_NEAREST)
    return gray,support,z,np.vstack((matrix,[0,0,1])) @ k


def isolate_depth_layer(mask,depth):
    """Select the continuous foreground depth layer supported inside the mask."""
    valid = (mask>0)&(depth>0)
    z=np.sort(depth[valid])
    if len(z)<12:
        return mask,depth
    groups=np.split(z,np.flatnonzero(np.diff(z)>.010)+1)
    main=max(groups,key=len)
    median=np.median(main)
    mad=np.median(np.abs(main-median))
    radius=max(.025, 4.5*mad)
    keep=valid & (depth>=max(main[0],median-radius)) & (depth<=min(main[-1],median+radius))
    return keep.astype(np.uint8),np.where(keep,depth,0.)


def supported_depth(raw_mask, depth):
    """Bridge small holes only when nearby observed depths agree."""
    raw = raw_mask.astype(np.uint8)
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))
    foreground = cv2.erode(closed, np.ones((5,5),np.uint8))
    valid = (raw > 0) & (depth > 0)
    # Do not borrow depth from an occluder outside the selected object.
    z = np.where(valid,depth,0.0)
    kernel = (5,5)
    n = cv2.boxFilter(valid.astype(np.float32),-1,kernel,normalize=False)
    mean = cv2.boxFilter(z,-1,kernel,normalize=False)/np.maximum(n,1)
    mean2 = cv2.boxFilter(z*z,-1,kernel,normalize=False)/np.maximum(n,1)
    fill = (foreground>0) & ~valid & (n>=5) & ((mean2-mean*mean)<.004**2)
    corrected = np.where(fill,mean,depth)
    foreground[~(valid|fill)] = 0
    return foreground, corrected


def appearance(gray):
    return cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)


def samples(gray, mask, depth, k, pose):
    y, x = np.nonzero(mask[::2, ::2])
    x, y = x * 2, y * 2
    z = depth[y, x]
    ok = (z > 0) & np.isfinite(z)
    uv = np.column_stack((x[ok], y[ok]))
    return transform(lift(uv, z[ok], k), np.linalg.inv(pose)), appearance(gray)[
        y[ok], x[ok]
    ]


def direct(pose, views, gray, mask, depth, k):
    if not views:
        return pose
    src, ref = (np.concatenate(v) for v in zip(*views))
    intensity = appearance(gray)
    gy, gx = np.gradient(intensity)
    # Gradients of depth are used only on continuous foreground patches.
    dy, dx = np.gradient(depth)
    h, w = gray.shape
    for _ in range(5):
        pts = transform(src, pose)
        uv = pts[:, :2] / np.maximum(0.01, pts[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        x, y = np.floor(uv).astype(int).T
        valid = (x >= 1) & (y >= 1) & (x < w - 2) & (y < h - 2)
        x, y = x.clip(1, w - 3), y.clip(1, h - 3)
        valid &= (mask[y, x] > 0) & (np.abs(pts[:, 2] - depth[y, x]) < 0.016)
        valid &= (np.abs(dx[y, x]) < 0.01) & (np.abs(dy[y, x]) < 0.01)
        if valid.sum() < 30:
            break
        p, xy, x, y = pts[valid], uv[valid], x[valid], y[valid]
        ax, ay = (xy - np.column_stack((x, y))).T

        def interpolate(img):
            return (1 - ay) * ((1 - ax) * img[y, x] + ax * img[y, x + 1]) + ay * (
                (1 - ax) * img[y + 1, x] + ax * img[y + 1, x + 1]
            )

        residual_color = (interpolate(intensity) - ref[valid]) / 9
        residual_depth = (depth[y, x] + dx[y, x] * ax + dy[y, x] * ay - p[:, 2]) / 0.003
        center = p.mean(0)
        jacobians = []
        residuals = []
        for u, v, res, scale, is_depth in (
            (gx[y, x], gy[y, x], residual_color, 9, False),
            (dx[y, x], dy[y, x], residual_depth, 0.003, True),
        ):
            jx = u * k[0, 0] / p[:, 2]
            jy = v * k[1, 1] / p[:, 2]
            jz = -(jx * p[:, 0] + jy * p[:, 1]) / p[:, 2] - int(is_depth)
            grad = np.column_stack((jx, jy, jz)) / scale
            jac = np.column_stack((np.cross(p - center, grad), grad))
            weight = 1 / np.sqrt(1 + res**2)
            jacobians.append(weight[:, None] * jac)
            residuals.append(weight * res)
        jac = np.vstack(jacobians)
        step = np.linalg.lstsq(jac, -np.concatenate(residuals), rcond=1e-8)[0]
        if np.linalg.norm(step[:3]) > 0.12 or np.linalg.norm(step[3:]) > 0.012:
            break
        rot = cv2.Rodrigues(step[:3])[0]
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = rot, center + step[3:] - rot @ center
        pose = delta @ pose
        if np.linalg.norm(step[:3]) < 0.0005 and np.linalg.norm(step[3:]) < 0.0001:
            break
    return pose


def descriptors(image, mask):
    x,y,w,h = cv2.boundingRect(mask)
    if min(w,h)<8:
        return np.empty((0,2)), None
    x0,y0 = max(0,x-8),max(0,y-8)
    roi=np.s_[y0:y+h+8,x0:x+w+8]
    scale=2
    crop=cv2.resize(image[roi],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    support=cv2.resize(mask[roi],None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
    features,desc=cv2.SIFT_create(nfeatures=300, contrastThreshold=.012).detectAndCompute(crop,support)
    if not features or desc is None:
        return np.empty((0,2)), None
    uv=(np.array([f.pt for f in features])+.5)/scale-.5 + [x0,y0]
    desc=np.sqrt(desc / np.maximum(1.,desc.sum(axis=1,keepdims=True)))
    return uv,desc


def correspondence_support(view, pose, image, mask, depth, k):
    src, colors = view.dense
    pts = transform(src,pose)
    uv = pts[:,:2] / np.maximum(.01,pts[:,2:]) * k.diagonal()[:2] + k[:2,2]
    u,v = np.rint(uv).astype(int).T
    h,w = image.shape
    valid = (u>=0)&(v>=0)&(u<w)&(v<h)
    u,v = u.clip(0,w-1),v.clip(0,h-1)
    measured = valid & (mask[v,u]>0) & (np.abs(depth[v,u]-pts[:,2])<.008)
    measured &= np.abs(appearance(image)[v,u]-colors) < 18
    return np.count_nonzero(measured)/max(1,len(src))


def recover_pose(last, velocity, image, mask, depth, k):
    """Seed translational capture from visible depth, then verify the raw view."""
    src, colors = last.dense
    y, x = np.nonzero(mask & (depth > 0))
    if len(src) < 30 or len(x) < 30:
        return None
    current = lift(np.column_stack((x, y)), depth[y, x], k)
    seed = velocity @ last.pose
    seed[:3, 3] += np.median(current, axis=0) - np.median(transform(src, seed), axis=0)
    pose = direct(seed, [last.dense], image, mask, depth, k)
    pts = transform(src, pose)
    uv = pts[:, :2] / np.maximum(0.01, pts[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
    u, v = np.rint(uv).astype(int).T
    h, w = image.shape
    valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v = u.clip(0, w - 1), v.clip(0, h - 1)
    supported = valid & (mask[v, u] > 0) & (np.abs(depth[v, u] - pts[:, 2]) < 0.008)
    supported &= np.abs(appearance(image)[v, u] - colors) < 18
    return pose if supported.sum() >= max(24, 0.45 * len(src)) else None


def points(uv, depths, intrinsics):
    return (
        np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(intrinsics).T
    ) * depths[:, None]


def register(anchor, current, intrinsics, engine, anchor_intrinsics=None):
    gray, mask, depth = anchor
    image, support, observed = current
    x, y, w, h = cv2.boundingRect(mask | support)
    x0, y0 = max(x - 12, 0), max(y - 12, 0)
    roi = np.s_[y0 : y + h + 12, x0 : x + w + 12]
    if min(gray[roi].shape) < 16:
        return None
    flow = engine.calc(
        np.ascontiguousarray(gray[roi]), np.ascontiguousarray(image[roi]), None
    )
    rows, cols = np.nonzero(mask[::3, ::3])
    u, v = 3 * cols, 3 * rows
    uv = np.column_stack((u, v))
    dest = uv + flow[v - y0, u - x0]
    ix, iy = np.rint(dest).astype(int).T
    keep = (ix >= 0) & (ix < image.shape[1]) & (iy >= 0) & (iy < image.shape[0])
    u, v, ix, iy, dest = (a[keep] for a in (u, v, ix, iy, dest))
    keep = (support[iy, ix] > 0) & (depth[v, u] > 0) & (observed[iy, ix] > 0)
    src = points(np.column_stack((u, v))[keep], depth[v, u][keep], intrinsics if anchor_intrinsics is None else anchor_intrinsics)
    dst = points(dest[keep], observed[iy, ix][keep], intrinsics)
    if len(src) < 30:
        return None
    selected = np.ones(len(src), dtype=bool)
    for cutoff in (0.025, 0.012, 0.007, None):
        a, b = src[selected], dst[selected]
        left, _, right = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
        rot = right.T @ left.T
        if np.linalg.det(rot) < 0:
            right[-1] *= -1
            rot = right.T @ left.T
        shift = b.mean(0) - rot @ a.mean(0)
        if cutoff is not None:
            selected = np.linalg.norm(src @ rot.T + shift - dst, axis=1) < cutoff
            if selected.sum() < max(30, 0.4 * len(src)):
                return None
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, shift
    return pose


class MultiviewRgbdBackend:
    """Opt-in CPU pose owner for one registered camera/object observation stream.

    The tracking gauge has the initial camera's axes and origin. Historical
    pose rows stay fixed; their geometry can be retired when a raw view leaves
    the bounded reference set.
    """

    def __init__(self):
        self._tracker = LandmarkViews(refine=True, recover=True)
        self._rows = {}
        self._ids = {}
        self._index = 0
        self._stream_key = None
        self._calibration = None
        self._last_times = None

    def track_registered(self, frame):
        if self._tracker is None:
            raise RuntimeError("pose backend is closed")
        key = tuple(frame.stream_key)
        times = (frame.color_timestamp_ns, frame.depth_timestamp_ns)
        calibration = (frame.depth_mm.shape, frame.intrinsics.tobytes())
        if self._stream_key is not None and (
            key != self._stream_key or calibration != self._calibration
        ):
            raise ValueError("stream or calibration changed; start a new backend")
        if self._last_times and any(a <= b for a, b in zip(times, self._last_times)):
            raise ValueError("observation timestamps must advance")
        evidence = frame.evidence_hash
        old_view = self._tracker.last
        pose = self._tracker.update(frame)
        identity = f"{self._index:06d}"
        status = "not_observable" if pose is None else "candidate"
        row = dict(
            backend_frame_id=identity,
            color_timestamp_ns=str(times[0]),
            depth_timestamp_ns=str(times[1]),
            input_evidence_hash=evidence,
            status=status,
            camera_from_object=None if pose is None else pose.tolist(),
        )
        retained = set(self._tracker.views)
        if self._tracker.last is not None:
            retained.add(self._tracker.last)
        ids = {view: value for view, value in self._ids.items() if view in retained}
        if self._tracker.last is not old_view:
            ids[self._tracker.last] = identity
        wanted = set(ids.values())
        if pose is not None:
            wanted.add(identity)
        rows = {idx: value for idx, value in self._rows.items() if idx in wanted}
        if identity in wanted:
            rows[identity] = row
        history = dict(
            scope="currently_retained_backend_observations_not_complete_trajectory",
            as_of_color_timestamp_ns=str(times[0]),
            as_of_depth_timestamp_ns=str(times[1]),
            stream_key=list(key),
            observations=deepcopy(list(rows.values())),
            retired_backend_frame_ids=sorted(set(self._rows) - set(rows)),
            world_pose_authorized=False,
        )
        self._rows, self._ids = rows, ids
        self._stream_key, self._calibration, self._last_times = key, calibration, times
        self._index += 1
        return dict(
            schema="evidencescene.multiview-rgbd-camera-local-candidate.v1",
            **deepcopy(row),
            stream_key=list(key),
            camera_frame_id=key[4],
            selected_object_id=key[6],
            output_index=self._index - 1,
            object_frame_definition="initial_camera_tracking_gauge",
            pose_time_basis="depth_sensor_timestamp",
            world_pose_authorized=False,
            reason=None if pose is not None else "insufficient_registration_support",
            retained_pose_snapshot=history,
        )

    def close(self):
        self._tracker = None
        self._rows.clear()
        self._ids.clear()
