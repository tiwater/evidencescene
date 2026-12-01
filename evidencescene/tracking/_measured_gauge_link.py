"""Verify a camera-to-camera link from first-view bearings and later measured depth."""
import cv2
import numpy as np

from ._multiview_registration import lift, transform


def normalized_gray(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    values = gray[mask != 0]
    if values.size == 0:
        return gray
    lower, upper = np.percentile(values, [10, 90])
    gain = 160 / max(upper - lower, 16)
    return np.clip((gray.astype(np.float32) - lower) * gain + 40, 0, 255).astype(np.uint8)


def measured_pixels(gray, depth_m, mask):
    # Every lifted point uses its own measured range. Reject isolated readings
    # and depth boundaries without requiring a fully populated neighborhood.
    interior = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
    usable = interior & (depth_m > 0)
    padded = np.pad(depth_m, 1)
    support = np.zeros(depth_m.shape, np.uint8)
    for dy in range(3):
        for dx in range(3):
            neighbor = padded[dy:dy + depth_m.shape[0], dx:dx + depth_m.shape[1]]
            support += (neighbor > 0) & (abs(neighbor - depth_m) < .012)
    usable &= support >= 4
    # Select the strongest measured image location per cell. Unlike detecting
    # corners first, this preserves correspondences on partially sampled depth.
    strength = cv2.cornerMinEigenVal(gray, 5)
    y, x = np.nonzero(usable & (strength > 1e-5))
    cell = (y // 4) * ((gray.shape[1] + 3) // 4) + x // 4
    order = np.lexsort((-strength[y, x], cell))
    first = np.unique(cell[order], return_index=True)[1]
    indices = order[first]
    if len(indices) > 800:
        indices = indices[np.linspace(0, len(indices) - 1, 800, dtype=int)]
    return np.column_stack((x[indices], y[indices])).astype(np.float32)


class FirstViewBearings:
    def __init__(self, frame, *, cuda=False, get_flow_model=None):
        self.image = normalized_gray(frame.color_rgb, frame.mask)
        self.mask = np.asarray(frame.mask > 0, np.uint8)
        self.depth = frame.depth_mm
        self.intrinsics = frame.intrinsics.copy()
        self.source_hash = frame.evidence_hash
        corners = cv2.goodFeaturesToTrack(self.image, 400, .002, 3,
                                           mask=cv2.erode(self.mask,np.ones((3,3),np.uint8)))
        self.pixels = None if corners is None else corners[:,0]
        self.attempts = 0
        from ._scene_motion_link import SceneMotionLink
        self.scene_motion = SceneMotionLink(frame, cuda=cuda)
        self.silhouette = None
        self.get_flow_model = get_flow_model
        self.range_witness = None
        self.flow_view = None
        if get_flow_model is not None:
            from ._temporal_bearing_recovery import TargetView
            self.flow_view = TargetView.read(frame, 0, None)

    def link(self, frame, *, verify_silhouette=False):
        self.attempts += 1
        estimate = self.object_link(frame)
        if estimate is not None:
            return estimate
        if not verify_silhouette:
            return self.scene_motion.estimate(frame)
        background = self.scene_motion.estimate_background(frame)
        if background is None:
            return None
        linked = self.scene_motion.link_target(frame, background)
        if linked is not None:
            return linked
        if self.silhouette is None:
            from ._silhouette_gauge import SilhouetteGauge
            self.silhouette = SilhouetteGauge(self.scene_motion)
        silhouette_link = self.silhouette.check(frame, background)
        if silhouette_link is not None or self.flow_view is None:
            return silhouette_link
        from ._foreground_flow_gauge import RangeMotionWitness, verify_flow
        flow = verify_flow(self.flow_view, frame, background, self.get_flow_model)
        if flow is None or flow[1].get("range_sampling") != "measured":
            return flow
        if self.range_witness is not None:
            confirmed = self.range_witness.confirm(frame, flow, self.get_flow_model)
            if confirmed is not None:
                return confirmed
        self.range_witness = RangeMotionWitness(frame, flow, self.scene_motion.cuda)
        return None

    def object_link(self, frame):
        if self.pixels is None or len(self.pixels)<20:
            return None
        mask=np.asarray(frame.mask>0,np.uint8)
        z=frame.depth_mm*.001
        if np.count_nonzero(mask & (z>0)) < max(30,.25*mask.sum()):
            return None
        current = normalized_gray(frame.color_rgb, mask)
        dst = measured_pixels(current, z, mask)
        if len(dst) < 20:
            return None
        first_box = np.asarray(cv2.boundingRect(self.mask))
        current_box = np.asarray(cv2.boundingRect(mask))
        shift = first_box[:2] - current_box[:2] + .5 * (first_box[2:] - current_box[2:])
        opts = dict(winSize=(19, 19), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        src, found, _ = cv2.calcOpticalFlowPyrLK(current, self.image, dst, (dst + shift).astype(np.float32), **opts)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(self.image, current, src, dst.copy(), **opts)
        h, w = mask.shape
        u, v = np.rint(src).astype(int).T
        keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        keep &= self.mask[v.clip(0, h - 1), u.clip(0, w - 1)] > 0
        keep &= (found.ravel() > 0) & (reverse.ravel() > 0) & (np.linalg.norm(back - dst, axis=1) < .8)
        src, dst = src[keep], dst[keep]
        if len(src) < 20:
            return None
        x, y = dst.astype(int).T
        depth = z[y, x]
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
