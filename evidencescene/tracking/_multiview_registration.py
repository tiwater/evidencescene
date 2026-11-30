"""Register multiple raw RGB-D views to canonical landmarks using sparse optical flow."""

from dataclasses import dataclass
import math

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
    r = float(np.einsum("ij,ij->", a[:3, :3], b[:3, :3]))
    return math.acos(min(1.0, max(-1.0, (r - 1.0) * 0.5)))


def _cross3(a, b):
    return np.column_stack(
        (
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        )
    )


def _lk_crop_extent(shape, src, guess, mask_bounds=None, pad=80):
    """Bottom-right 4-aligned crop keeping origin (0, 0) for exact float32 LK parity."""
    height, width = shape
    x_max = float(src[:, 0].max())
    y_max = float(src[:, 1].max())
    in_bounds = (
        (guess[:, 0] >= 0.0)
        & (guess[:, 0] < width)
        & (guess[:, 1] >= 0.0)
        & (guess[:, 1] < height)
    )
    if np.any(in_bounds):
        x_max = max(x_max, float(guess[in_bounds, 0].max()))
        y_max = max(y_max, float(guess[in_bounds, 1].max()))
    if mask_bounds is not None and mask_bounds[2] > 0:
        x_max = max(x_max, float(mask_bounds[0] + mask_bounds[2]))
        y_max = max(y_max, float(mask_bounds[1] + mask_bounds[3]))
    x1 = min(width, (int(math.ceil(x_max)) + pad + 3) & ~3)
    y1 = min(height, (int(math.ceil(y_max)) + pad + 3) & ~3)
    return max(x1, min(width, 64)), max(y1, min(height, 64))


def masked_corners(image, mask):
    _, y, _, height = cv2.boundingRect(mask)
    if not height:
        return None
    # Preserve the original row width and OpenCV's horizontal vectorization
    # so repeated texture keeps the same corner responses and tie ordering.
    # The halo covers Sobel, block integration and nonmaximum suppression.
    top = max(0, y - 4)
    region = np.s_[top:y + height + 4, :]
    corners = cv2.goodFeaturesToTrack(image[region], 200, 0.004, 4, mask=mask[region])
    if corners is not None:
        corners[:, :, 1] += top
    return corners


def surface_depth(depth, mask, x, y):
    """Denoise sparse depth on the same ray using step-symmetric opposite surface samples."""
    center = depth[y, x]
    # Inverse depth is affine in image coordinates on a plane. Opposite
    # pairs estimate its center on a tilted surface, while the second-difference
    # planarity gate blocks step-edge blending when one neighbor crosses a jump.
    estimates = [center]
    h, w = depth.shape
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        lx, rx = (x - dx).clip(0, w - 1), (x + dx).clip(0, w - 1)
        ly, ry = (y - dy).clip(0, h - 1), (y + dy).clip(0, h - 1)
        left, right = depth[ly, lx], depth[ry, rx]
        sum_lr = left + right
        inv_lr = (1.0 / np.maximum(left, 1e-12)) + (1.0 / np.maximum(right, 1e-12))
        inv_c2 = 2.0 / np.maximum(center, 1e-12)
        valid = (
            (lx + rx == 2 * x)
            & (ly + ry == 2 * y)
            & (center > 0)
            & (mask[ly, lx] > 0)
            & (mask[ry, rx] > 0)
            & (np.abs(left - center) < 0.009)
            & (np.abs(right - center) < 0.009)
            & (np.abs(inv_lr - inv_c2) < 0.0065)
            & (left > 0)
            & (right > 0)
        )
        estimates.append(
            np.where(valid, (2.0 * left * right) / np.maximum(sum_lr, 1e-12), center)
        )
    return np.median(estimates, axis=0)


class LandmarkViews:
    def __init__(self):
        self.sample_depth = surface_depth
        self.refine = direct
        self.frame_index = 0
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.views = []
        self.last = None
        self.pose = np.eye(4)
        self.velocity = np.eye(4)

    def make_view(self, image, mask, depth, k, pose):
        corners = masked_corners(image, mask)
        if corners is None:
            return None
        uv = corners[:, 0]
        x, y = np.rint(uv).astype(int).T
        z = self.sample_depth(depth, mask, x, y)
        keep = (z > 0) & np.isfinite(z)
        if keep.sum() < 6:
            return None
        xyz = lift(uv[keep], z[keep], k)
        view = View(image, uv[keep], transform(xyz, np.linalg.inv(pose)), pose)
        view.intrinsics = k.copy()
        view.dense = samples(image, mask, depth, k, pose)
        view.raw = (image, mask, depth)
        return view

    def matches(self, view, prediction, image, mask, depth, k, mask_bounds=None):
        src = view.pixels
        xyz = transform(view.landmarks, prediction)
        guess = (
            xyz[:, :2] / np.maximum(0.01, xyz[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        ).astype(np.float32)
        opts = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        h, w = image.shape
        x1, y1 = _lk_crop_extent((h, w), src, guess, mask_bounds=mask_bounds)
        if x1 < w or y1 < h:
            src_img = np.ascontiguousarray(view.image[:y1, :x1])
            dst_img = np.ascontiguousarray(image[:y1, :x1])
        else:
            src_img, dst_img = view.image, image
        dst, forward, _ = cv2.calcOpticalFlowPyrLK(
            src_img, dst_img, src, guess, **opts
        )
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(
            dst_img, src_img, dst, src.copy(), **opts
        )
        x, y = np.rint(dst).astype(int).T
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        valid &= (
            (forward.ravel() > 0)
            & (reverse.ravel() > 0)
            & (np.linalg.norm(back - src, axis=1) < 1.2)
        )
        valid &= (mask[y, x] > 0) & (depth[y, x] > 0)
        return (
            view.landmarks[valid],
            dst[valid],
            self.sample_depth(depth, mask, x[valid], y[valid]),
        )

    def track_local(self, image, mask, depth, k):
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
        mask_bounds = cv2.boundingRect(mask)
        matches = [
            self.matches(v, prediction, image, mask, depth, k, mask_bounds=mask_bounds)
            for v in selected
        ]
        src, uv, z = (np.concatenate(a) for a in zip(*matches))
        pose = self._fit(src, uv, z, k)
        if pose is None:
            delta = register(
                self.last.raw, (image, mask, depth), k, self.flow, self.last.intrinsics
            )
            if delta is not None:
                pose = delta @ self.last.pose
        if pose is None:
            pose = recover_pose(
                self.last, self.velocity, image, mask, depth, k, self.refine
            )
        if pose is None:
            self.velocity = np.eye(4)
            return None
        pose = self.refine(pose, [v.dense for v in selected], image, mask, depth, k)
        self.velocity = pose @ np.linalg.inv(self.pose)
        self.pose = pose
        view = self.make_view(image, mask, depth, k, pose)
        if view is not None:
            self.last.raw = None
            self.last = view
            if (
                min(distance(v.pose, pose) for v in self.views) > 0.18
                and len(self.views) < 48
            ):
                self.views.append(view)
        return pose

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
        return pose


def calibrated_crop(image, mask, depth, k):
    """Resample an object ROI while retaining its own metric camera calibration."""
    x, y, w, h = cv2.boundingRect(mask)
    scale = min(4.0, 144 / max(w, h))
    size = 176
    matrix = np.array(
        [
            [scale, 0, size / 2 - (x + w / 2) * scale],
            [0, scale, size / 2 - (y + h / 2) * scale],
        ]
    )
    grid = (size, size)
    gray = cv2.warpAffine(image, matrix, grid, flags=cv2.INTER_CUBIC)
    support = cv2.warpAffine(mask, matrix, grid, flags=cv2.INTER_NEAREST)
    z = cv2.warpAffine(depth.astype(np.float32), matrix, grid, flags=cv2.INTER_NEAREST)
    return gray, support, z, np.vstack((matrix, [0, 0, 1])) @ k


def supported_depth(raw_mask, depth):
    """Bridge small holes only when nearby observed depths agree."""
    raw = np.ascontiguousarray(raw_mask, dtype=np.uint8)
    x, y, width, height = cv2.boundingRect(raw)
    if not width:
        return np.zeros_like(raw), depth.copy()
    # Closing reads three pixels on each pass; the final erosion reads two.
    # Preserve the real image border where the object touches the sensor edge.
    ys = slice(max(0, y - 8), min(raw.shape[0], y + height + 8))
    xs = slice(max(0, x - 8), min(raw.shape[1], x + width + 8))
    if ys.start == xs.start == 0 and (ys.stop, xs.stop) == raw.shape:
        return _condition_crop(raw, depth)
    foreground = np.zeros_like(raw)
    corrected = depth.copy()
    foreground[ys, xs], corrected[ys, xs] = _condition_crop(raw[ys, xs], depth[ys, xs])
    return foreground, corrected


def _condition_crop(raw, depth):
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    foreground = cv2.erode(closed, np.ones((5, 5), np.uint8))
    valid = (raw > 0) & (depth > 0)
    # Do not borrow depth from an occluder outside the selected object.
    z = np.where(valid, depth, 0.0)
    kernel = (5, 5)
    n = cv2.boxFilter(valid.astype(np.float32), -1, kernel, normalize=False)
    mean = cv2.boxFilter(z, -1, kernel, normalize=False) / np.maximum(n, 1)
    mean2 = cv2.boxFilter(z * z, -1, kernel, normalize=False) / np.maximum(n, 1)
    fill = (foreground > 0) & ~valid & (n >= 5) & ((mean2 - mean * mean) < 0.004**2)
    corrected = np.where(fill, mean, depth)
    foreground[~(valid | fill)] = 0
    return foreground, corrected


def appearance(gray):
    return cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)


def samples(gray, mask, depth, k, pose):
    bx, by, bw, bh = cv2.boundingRect(mask)
    if not bw:
        pts = np.empty((0, 3), dtype=np.float64)
        col = np.empty((0,), dtype=np.float32)
        pts.setflags(write=False)
        col.setflags(write=False)
        return pts, col
    x0 = (bx + 1) & ~1
    y0 = (by + 1) & ~1
    ry, rx = np.nonzero(mask[y0 : by + bh : 2, x0 : bx + bw : 2])
    x = x0 + rx * 2
    y = y0 + ry * 2
    z = depth[y, x]
    ok = (z > 0) & np.isfinite(z)
    if not np.any(ok):
        pts = np.empty((0, 3), dtype=np.float64)
        col = np.empty((0,), dtype=np.float32)
        pts.setflags(write=False)
        col.setflags(write=False)
        return pts, col
    x_ok, y_ok = x[ok], y[ok]
    uv = np.column_stack((x_ok, y_ok))
    h, w = gray.shape
    top, left = max(0, by - 1), max(0, bx - 1)
    bottom, right = min(h, by + bh + 1), min(w, bx + bw + 1)
    blurred = appearance(gray[top:bottom, left:right])
    pts = transform(lift(uv, z[ok], k), np.linalg.inv(pose))
    col = blurred[y_ok - top, x_ok - left]
    pts.setflags(write=False)
    col.setflags(write=False)
    return pts, col


def direct(pose, views, gray, mask, depth, k):
    if not views:
        return pose
    src, ref = (np.concatenate(v) for v in zip(*views))
    h, w = gray.shape
    bx, by, bw, bh = cv2.boundingRect(np.ascontiguousarray(mask, np.uint8))
    if not bw:
        return pose
    # Include the one-pixel blur footprint, central-difference gradient stencil
    # and bilinear interpolation neighbor (x+1, y+1).
    top, left = max(0, by - 2), max(0, bx - 2)
    bottom, right = min(h, by + bh + 3), min(w, bx + bw + 3)
    intensity = appearance(gray[top:bottom, left:right])
    gy, gx = np.gradient(intensity)
    # Gradients of depth are used only on continuous foreground patches.
    depth_crop = depth[top:bottom, left:right]
    dy, dx = np.gradient(depth_crop)
    for _ in range(5):
        pts = transform(src, pose)
        uv = pts[:, :2] / np.maximum(0.01, pts[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        x, y = np.floor(uv).astype(int).T
        valid = (x >= 1) & (y >= 1) & (x < w - 2) & (y < h - 2)
        x, y = x.clip(1, w - 3), y.clip(1, h - 3)
        valid &= mask[y, x] > 0
        if not np.any(valid):
            break
        ly = (y - top).clip(0, bottom - top - 1)
        lx = (x - left).clip(0, right - left - 1)
        valid &= np.abs(pts[:, 2] - depth_crop[ly, lx]) < 0.016
        valid &= (np.abs(dx[ly, lx]) < 0.01) & (np.abs(dy[ly, lx]) < 0.01)
        if valid.sum() < 30:
            break
        p, xy, x, y = pts[valid], uv[valid], x[valid], y[valid]
        lx, ly = x - left, y - top
        ax, ay = (xy - np.column_stack((x, y))).T

        def interpolate(img):
            return (1 - ay) * ((1 - ax) * img[ly, lx] + ax * img[ly, lx + 1]) + ay * (
                (1 - ax) * img[ly + 1, lx] + ax * img[ly + 1, lx + 1]
            )

        residual_color = (interpolate(intensity) - ref[valid]) / 9
        residual_depth = (
            depth_crop[ly, lx] + dx[ly, lx] * ax + dy[ly, lx] * ay - p[:, 2]
        ) / 0.003
        center = p.mean(0)
        p_centered = p - center
        jacobians = []
        residuals = []
        for u, v, res, scale, is_depth in (
            (gx[ly, lx], gy[ly, lx], residual_color, 9, False),
            (dx[ly, lx], dy[ly, lx], residual_depth, 0.003, True),
        ):
            jx = u * k[0, 0] / p[:, 2]
            jy = v * k[1, 1] / p[:, 2]
            jz = -(jx * p[:, 0] + jy * p[:, 1]) / p[:, 2] - int(is_depth)
            grad = np.column_stack((jx, jy, jz)) / scale
            jac = np.column_stack((_cross3(p_centered, grad), grad))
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


def recover_pose(last, velocity, image, mask, depth, k, refine=direct):
    """Seed translational capture from visible depth, then verify the raw view."""
    src, colors = last.dense
    y, x = np.nonzero(mask & (depth > 0))
    if len(src) < 30 or len(x) < 30:
        return None
    current = lift(np.column_stack((x, y)), depth[y, x], k)
    seed = velocity @ last.pose
    seed[:3, 3] += np.median(current, axis=0) - np.median(transform(src, seed), axis=0)
    pose = refine(seed, [last.dense], image, mask, depth, k)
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
    src = points(
        np.column_stack((u, v))[keep],
        depth[v, u][keep],
        intrinsics if anchor_intrinsics is None else anchor_intrinsics,
    )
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


class PatchKeyframes(LandmarkViews):
    """Calibrated crop keyframes with classical scale-space descriptors and subpixel LK."""

    def __init__(self):
        super().__init__()
        self.bank = []
        self.recent_match = None
        self._last_crop = None
        self._native_bank = {}
        self.sift = cv2.SIFT_create(nfeatures=400, contrastThreshold=0.006)
        self.bf = cv2.BFMatcher()

    @staticmethod
    def store_descriptors(desc):
        return desc

    def prepare_image(self, img, mask):
        corners = self.sift.detect(img, mask)
        g = cv2.goodFeaturesToTrack(img, 200, 0.002, 5, mask=mask)
        if g is not None:
            corners = list(corners) + [
                cv2.KeyPoint(float(x), float(y), 6, 0) for x, y in g[:, 0]
            ]
        if not corners:
            return img, np.empty((0, 2), np.float32), None
        kp, desc = self.sift.compute(img, corners)
        uv = np.asarray([pt.pt for pt in kp], np.float32)
        desc = np.sqrt(desc / np.maximum(1.0, desc.sum(1, keepdims=True)))
        return img, uv, self.store_descriptors(desc)

    def match_descriptors(self, desc, now):
        pairs = self.bf.knnMatch(desc, now, k=2)
        back = self.bf.match(now, desc)
        pairs = [
            a
            for a, b in pairs
            if a.distance < 0.90 * b.distance
            and back[a.trainIdx].trainIdx == a.queryIdx
        ]
        return [m.queryIdx for m in pairs], [m.trainIdx for m in pairs]

    def pair(self, view, current):
        (image, uv, desc), ma, za, ka, pa, _, _ = view
        (target, xy, now), mb, zb, kb, _, _, _ = current
        if desc is None or now is None or min(len(desc), len(now)) < 8:
            return None
        source_indices, target_indices = self.match_descriptors(desc, now)
        if len(source_indices) < 8:
            return None
        src = uv[source_indices]
        init = xy[target_indices]
        opts = dict(winSize=(13, 13), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        uv2, fw, _ = cv2.calcOpticalFlowPyrLK(image, target, src, init.copy(), **opts)
        back, rv, _ = cv2.calcOpticalFlowPyrLK(target, image, uv2, src.copy(), **opts)
        valid = (
            (fw.ravel() > 0)
            & (rv.ravel() > 0)
            & (np.linalg.norm(src - back, axis=1) < 1.5)
            & (np.linalg.norm(uv2 - init, axis=1) < 4)
        )
        x, y = np.rint(src).astype(int).T
        u, v = np.rint(uv2).astype(int).T
        h, w = mb.shape
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        u, v = u.clip(0, w - 1), v.clip(0, h - 1)
        valid &= (ma[y, x] > 0) & (mb[v, u] > 0) & (za[y, x] > 0) & (zb[v, u] > 0)
        src3 = transform(
            lift(src[valid], za[y[valid], x[valid]], ka), np.linalg.inv(pa)
        )
        dst = uv2[valid]
        z = zb[v[valid], u[valid]]
        pose = self._fit(src3, dst, z, kb)
        if pose is None:
            return None
        err = np.linalg.norm(transform(src3, pose) - lift(dst, z, kb), axis=1)
        cells = len(np.unique(np.floor(dst[err < 0.006] / 7), axis=0))
        return (pose, cells) if cells >= 8 else None

    @staticmethod
    def prepare_depth(mask, depth_mm):
        return supported_depth(mask, depth_mm * 0.001)

    def update(self, frame):
        return self.update_rgbd(frame.color_rgb, frame.depth_mm, frame.mask, frame.intrinsics)

    def update_rgbd(self, rgb, depth_mm, mask, intrinsics):
        self.frame_index += 1
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        support, depth = self.prepare_depth(mask, depth_mm)
        return self.track_observation(gray, support, depth, intrinsics)

    @staticmethod
    def _native_rgbd_score(candidate, nat_dense, gray, mask, depth, k):
        s_pts, s_col = nat_dense
        if len(s_pts) < 30:
            return 0.0
        h, w = gray.shape
        bx, by, bw, bh = cv2.boundingRect(mask)
        if not bw:
            return 0.0
        top, left = max(0, by - 2), max(0, bx - 2)
        bottom, right = min(h, by + bh + 3), min(w, bx + bw + 3)
        intensity = appearance(gray[top:bottom, left:right])
        depth_crop = depth[top:bottom, left:right]
        dy, dx = np.gradient(depth_crop)
        q = transform(s_pts, candidate)
        uv = q[:, :2] / np.maximum(0.01, q[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        xq, yq = np.floor(uv).astype(int).T
        ok = (xq >= 1) & (yq >= 1) & (xq < w - 2) & (yq < h - 2)
        xc, yc = xq.clip(1, w - 3), yq.clip(1, h - 3)
        ok &= mask[yc, xc] > 0
        if not np.any(ok):
            return 0.0
        ly = (yc - top).clip(0, bottom - top - 1)
        lx = (xc - left).clip(0, right - left - 1)
        ok &= (
            (np.abs(q[:, 2] - depth_crop[ly, lx]) < 0.016)
            & (np.abs(dx[ly, lx]) < 0.01)
            & (np.abs(dy[ly, lx]) < 0.01)
        )
        if ok.sum() < 30:
            return 0.0
        pq, uvq, xv, yv = q[ok], uv[ok], xc[ok], yc[ok]
        lxv, lyv = xv - left, yv - top
        ax, ay = (uvq - np.column_stack((xv, yv))).T
        c_interp = (1.0 - ay) * (
            (1.0 - ax) * intensity[lyv, lxv] + ax * intensity[lyv, lxv + 1]
        ) + ay * (
            (1.0 - ax) * intensity[lyv + 1, lxv] + ax * intensity[lyv + 1, lxv + 1]
        )
        rc = (c_interp - s_col[ok]) / 9.0
        rd = (
            depth_crop[lyv, lxv] + dx[lyv, lxv] * ax + dy[lyv, lxv] * ay - pq[:, 2]
        ) / 0.003
        return float(np.sum(1.0 / (1.0 + rc * rc) + 1.0 / (1.0 + rd * rd)))

    def track_observation(self, gray, mask, depth, intrinsics):
        previous = self.pose.copy()
        pose = self.track_local(gray, mask, depth, intrinsics)
        if self.bank and self.frame_index % 8 and pose is not None:
            return pose
        if mask.sum() < 20:
            return pose
        img, crop_mask, crop_depth, k = calibrated_crop(gray, mask, depth, intrinsics)
        self._last_crop = (self.frame_index, (img, crop_mask, crop_depth, k))
        tensor = self.prepare_image(img, crop_mask)
        observation = (tensor, crop_mask, crop_depth, k, pose, None, self.frame_index)
        centers = [
            i
            for i in sorted(
                range(len(self.bank)),
                key=lambda i: distance(self.bank[i][4], self.pose),
            )[:2]
        ]
        if self.bank and 0 not in centers:
            centers.append(0)
        checks = [self.bank[i] for i in centers]
        if self.recent_match is not None:
            checks.append(self.recent_match)
        bestscore = 0
        best = None
        for view in checks:
            result = self.pair(view, observation)
            if result is None:
                continue
            proposal, count = result
            # Independently matched support at the oldest raw view reduces accumulated drift.
            quality = min(count, 80) / (1 + 0.001 * view[-1])
            if quality > bestscore:
                bestscore = quality
                best = proposal, view
        if best is not None:
            new, view = best
            new = self.refine(new, [view[5]], img, crop_mask, crop_depth, k)
            accept = True
            nat_entry = self._native_bank.get(view[-1])
            if (
                nat_entry is not None
                and pose is not None
                and distance(new, pose) < 0.05
                and np.linalg.norm(new[:3, 3] - pose[:3, 3]) < 0.006
            ):
                ref_pose, nat_dense = nat_entry
                if ref_pose is not view[4]:
                    pts_n, col_n = nat_dense
                    upd_n = transform(pts_n, np.linalg.inv(view[4]) @ ref_pose)
                    upd_n.setflags(write=False)
                    nat_dense = (upd_n, col_n)
                    self._native_bank[view[-1]] = (view[4], nat_dense)
                s_new = self._native_rgbd_score(
                    new, nat_dense, gray, mask, depth, intrinsics
                )
                s_loc = self._native_rgbd_score(
                    pose, nat_dense, gray, mask, depth, intrinsics
                )
                if s_loc > 0.0 and s_new < 0.985 * s_loc:
                    accept = False
            if accept:
                if pose is not None and self.last.pose is pose:
                    correction = np.linalg.inv(new) @ pose
                    self.last.landmarks = transform(self.last.landmarks, correction)
                    pts, colors = self.last.dense
                    updated = transform(pts, correction)
                    updated.setflags(write=False)
                    self.last.dense = updated, colors
                    self.last.pose = new
                pose = self.pose = new
                self.velocity = new @ np.linalg.inv(previous)
        if pose is not None:
            stored = (
                tensor,
                crop_mask,
                crop_depth,
                k,
                pose,
                samples(img, crop_mask, crop_depth, k, pose),
                self.frame_index,
            )
            nat_d = (
                self.last.dense
                if (self.last is not None and self.last.pose is pose)
                else samples(gray, mask, depth, intrinsics, pose)
            )
            self._native_bank[self.frame_index] = (pose, nat_d)
            if len(self._native_bank) > 52:
                keep_ids = {b[-1] for b in self.bank} | {self.frame_index}
                for k_id in list(self._native_bank):
                    if k_id not in keep_ids:
                        del self._native_bank[k_id]
            self.recent_match = stored
            if len(self.bank) < 48 and (
                not self.bank or min(distance(v[4], pose) for v in self.bank) > 0.17
            ):
                self.bank.append(stored)
        return pose

    def retained_anchor_indices(self):
        for anchor in self.bank:
            yield anchor[-1] - 1
        if self.recent_match is not None:
            yield self.recent_match[-1] - 1
