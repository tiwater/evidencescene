"""Pure-sensor camera-motion and target-bearing/depth/silhouette gauge verification."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ._multiview_registration import lift, transform
from ._sift_background_matches import cpu_sift_pairs, cuda_sift_pairs


def image_points(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    return (
        points[:, :2] / np.maximum(points[:, 2:], 0.01) * intrinsics.diagonal()[:2]
        + intrinsics[:2, 2]
    )


def _orthonormalize_se3(pose: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(pose[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = pose[:3, 3]
    return out


def _normalized_gray(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    values = gray[mask != 0]
    if values.size == 0:
        return gray
    lower, upper = np.percentile(values, [10.0, 90.0])
    gain = 160.0 / max(float(upper - lower), 16.0)
    return np.clip((gray.astype(np.float32) - float(lower)) * gain + 40.0, 0, 255).astype(
        np.uint8
    )


def _measured_foreground_pixels(
    gray: np.ndarray, depth_m: np.ndarray, mask_u8: np.ndarray
) -> np.ndarray:
    """Select strongest locally-coherent measured foreground locations per 4x4 cell."""
    interior = cv2.erode(mask_u8, np.ones((3, 3), np.uint8)).astype(bool)
    usable = interior & np.isfinite(depth_m) & (depth_m > 0.08) & (depth_m <= 4.5)
    if not np.any(usable):
        return np.empty((0, 2), dtype=np.float32)
    padded = np.pad(depth_m, 1)
    support = np.zeros(depth_m.shape, np.uint8)
    for dy in range(3):
        for dx in range(3):
            nb = padded[dy : dy + depth_m.shape[0], dx : dx + depth_m.shape[1]]
            support += (nb > 0.08) & (np.abs(nb - depth_m) < 0.012)
    usable &= support >= 4
    strength = cv2.cornerMinEigenVal(gray, 5)
    y, x = np.nonzero(usable & (strength > 1e-5))
    if len(x) == 0:
        return np.empty((0, 2), dtype=np.float32)
    cell = (y // 4) * ((gray.shape[1] + 3) // 4) + (x // 4)
    order = np.lexsort((-strength[y, x], cell))
    first = np.unique(cell[order], return_index=True)[1]
    indices = order[first]
    if len(indices) > 800:
        indices = indices[np.linspace(0, len(indices) - 1, 800, dtype=int)]
    return np.column_stack((x[indices], y[indices])).astype(np.float32)


def has_scene_depth_support(frame) -> bool:
    """Verify Frame 0 has physical background depth & resolved foreground before gauge init."""
    fg = np.asarray(frame.mask > 0, dtype=np.uint8)
    fg_px = int(np.count_nonzero(fg))
    if fg_px < 150:
        return False
    _, _, bw, bh = cv2.boundingRect(fg)
    if min(bw, bh) < 10:
        return False

    keep_bg = 1 - cv2.dilate(fg, np.ones((9, 9), np.uint8))
    bg_valid = (
        (keep_bg > 0)
        & np.isfinite(frame.depth_mm)
        & (frame.depth_mm >= 100)
        & (frame.depth_mm <= 5500)
    )
    n_bg = int(np.count_nonzero(bg_valid))
    if n_bg < 20:
        return False

    by_i, bx_i = np.nonzero(bg_valid)
    grid_w = (frame.depth_mm.shape[1] + 31) // 32
    bg_cells = len(np.unique((by_i // 32) * grid_w + (bx_i // 32)))
    if not (n_bg >= 128 and bg_cells >= 12):
        # Sparse physical range check: require >=3 spatially separated, locally coherent patches
        nearby = cv2.dilate(bg_valid.astype(np.uint8), np.ones((5, 5), np.uint8))
        n_cc, labels = cv2.connectedComponents(nearby)
        ids = labels[by_i, bx_i]
        centers = []
        coherent_total = 0
        for cid in range(1, n_cc):
            sel = ids == cid
            cnt = int(sel.sum())
            if cnt < 4:
                continue
            vals = frame.depth_mm[by_i[sel], bx_i[sel]].astype(np.float64)
            med = float(np.median(vals))
            if float(np.median(np.abs(vals - med))) <= 12.0:
                centers.append([float(bx_i[sel].mean()), float(by_i[sel].mean())])
                coherent_total += cnt
        if len(centers) < 3 or coherent_total < 20:
            return False
        pts_c = np.asarray(centers, dtype=np.float64)
        if float(np.linalg.eigvalsh(np.cov(pts_c.T))[0]) < 64.0:
            return False

    gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
    if float(gray[fg > 0].std()) >= 4.0:
        return True
    ring = (cv2.dilate(fg, np.ones((7, 7), np.uint8)) > 0) & (fg == 0)
    if not np.any(ring):
        return False
    fg_med = np.median(frame.color_rgb[fg > 0], axis=0)
    bg_med = np.median(frame.color_rgb[ring], axis=0)
    return float(np.max(np.abs(fg_med - bg_med))) >= 15.0


_SHARED_BG_SIFT = None


def _detect_bg_sift(sift, gray: np.ndarray, mask: np.ndarray):
    keep = 1 - cv2.dilate(mask, np.ones((9, 9), np.uint8))
    h, w = gray.shape
    if max(h, w) > 640:
        scale = 640.0 / float(max(h, w))
        new_size = (max(2, int(round(w * scale))), max(2, int(round(h * scale))))
        small_gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)
        small_keep = cv2.resize(keep, new_size, interpolation=cv2.INTER_NEAREST)
        keypoints, descriptors = sift.detectAndCompute(small_gray, small_keep)
        pts = (
            np.array([key.pt for key in keypoints], np.float32).reshape(-1, 2)
            / np.float32(scale)
        )
        return pts, descriptors
    keypoints, descriptors = sift.detectAndCompute(gray, keep)
    pts = np.array([key.pt for key in keypoints], np.float32).reshape(-1, 2)
    return pts, descriptors


def extract_background_sift(frame):
    """Extract grayscale, binary mask, and background SIFT features once per frame."""
    global _SHARED_BG_SIFT
    if _SHARED_BG_SIFT is None:
        _SHARED_BG_SIFT = cv2.SIFT_create(nfeatures=1200)
    gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
    mask = np.asarray(frame.mask > 0, dtype=np.uint8)
    pts, descriptors = _detect_bg_sift(_SHARED_BG_SIFT, gray, mask)
    return gray, mask, pts, descriptors


class SceneMotionLink:
    """Estimate background camera motion and verify rigid agreement on target sensors."""

    def __init__(self, frame, *, cuda: bool = False):
        self.cuda = bool(cuda)
        self.gpu_descriptors = None
        self.intrinsics = frame.intrinsics.astype(np.float64, copy=True)
        self.first_rgb = frame.color_rgb
        self.first_gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        self.first_norm_gray = None
        self.first_mask = np.asarray(frame.mask > 0, dtype=np.uint8)
        self.first_mask_dist = cv2.distanceTransform(
            1 - self.first_mask, cv2.DIST_L2, 3
        )
        bx, by, bw, bh = cv2.boundingRect(self.first_mask)
        h, w = self.first_mask.shape
        self.first_touches_edge = (
            bx == 0 or by == 0 or (bx + bw) >= w or (by + bh) >= h
        )
        self.first_depth = frame.depth_mm
        self.evidence = frame.evidence_hash
        self.sift = cv2.SIFT_create(nfeatures=1200)
        self.points, self.descriptors = self.background(self.first_gray, self.first_mask)
        self._fg_surface_cache = None
        self._fg_corners_cache = None

    @property
    def ready_for_gauge(self) -> bool:
        if self.descriptors is None or len(self.points) < 48:
            return False
        cells = np.floor(self.points / 32.0).astype(int)
        return len(np.unique(cells, axis=0)) >= 12

    def background(
        self, gray: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        return _detect_bg_sift(self.sift, gray, mask)

    def estimate_background(self, frame, *, current_bg=None):
        if current_bg is not None:
            gray, mask, points, desc = current_bg
        else:
            gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
            mask = np.asarray(frame.mask > 0, dtype=np.uint8)
            points, desc = self.background(gray, mask)
        if (
            desc is None
            or self.descriptors is None
            or min(len(desc), len(self.descriptors)) < 24
        ):
            return None
        if self.cuda:
            import cupy as cp

            if self.gpu_descriptors is None:
                self.gpu_descriptors = cp.asarray(self.descriptors, dtype=cp.float32)
            current_ids, reference_ids = cuda_sift_pairs(desc, self.gpu_descriptors)
        else:
            current_ids, reference_ids = cpu_sift_pairs(desc, self.descriptors)
        if len(current_ids) < 24:
            return None

        first = self.points[reference_ids]
        now = points[current_ids]
        h, w = gray.shape
        x, y = np.rint(now).astype(int).T
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        z = frame.depth_mm[y, x].astype(np.float64) * 0.001
        good = np.isfinite(z) & (z >= 0.08) & (z <= 6.0)
        first, now, z = first[good], now[good], z[good]
        if len(first) < 24:
            return None

        xyz = lift(now, z, self.intrinsics)
        cells = np.floor(first / 32.0).astype(int)
        held = (cells[:, 0] + 2 * cells[:, 1]) % 4 == 0
        if int((~held).sum()) < 15 or len(np.unique(cells[held], axis=0)) < 5:
            return None

        ok, r, t, inliers = cv2.solvePnPRansac(
            xyz[~held],
            first[~held],
            self.intrinsics,
            None,
            iterationsCount=160,
            reprojectionError=2.0,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 12:
            return None
        selected = np.flatnonzero(~held)[inliers.ravel()]
        r, t = cv2.solvePnPRefineLM(
            xyz[selected], first[selected], self.intrinsics, None, r, t
        )
        first_from_now = np.eye(4, dtype=np.float64)
        first_from_now[:3, :3] = cv2.Rodrigues(r)[0]
        first_from_now[:3, 3] = t.ravel()

        check = transform(xyz[held], first_from_now)
        errors = np.linalg.norm(
            image_points(check, self.intrinsics) - first[held], axis=1
        )
        valid = (check[:, 2] > 0.05) & (errors < 2.2)
        if (
            float(valid.mean()) < 0.70
            or len(np.unique(cells[held][valid], axis=0)) < 5
        ):
            return None

        # Cross-check against locally smooth measured reference background depth
        fx0, fy0 = np.rint(first[held][valid]).astype(int).T
        fx0, fy0 = np.clip(fx0, 1, w - 2), np.clip(fy0, 1, h - 2)
        patch_min = np.minimum.reduce(
            [
                self.first_depth[fy0 + dy, fx0 + dx]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ]
        )
        patch_max = np.maximum.reduce(
            [
                self.first_depth[fy0 + dy, fx0 + dx]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ]
        )
        z0_bg = self.first_depth[fy0, fx0].astype(np.float64) * 0.001
        has_z0 = (
            np.isfinite(z0_bg)
            & (patch_min >= 80)
            & (patch_max <= 6000)
            & ((patch_max - patch_min) <= 20)
        )
        if int(np.count_nonzero(has_z0)) >= 10:
            dz_bg = np.abs(check[valid][has_z0, 2] - z0_bg[has_z0])
            if float(np.median(dz_bg)) > 0.035:
                return None

        return (
            first_from_now,
            gray,
            mask,
            dict(
                fit_inliers=int(len(selected)),
                background_validation_inliers=int(valid.sum()),
            ),
        )

    def estimate(self, frame, *, current_bg=None):
        background = self.estimate_background(frame, current_bg=current_bg)
        if background is None:
            return None
        return self.link_target(frame, background)

    def link(self, frame, *, allow_object_pnp: bool = False, current_bg=None):
        """Link frame into self's camera gauge via background+target or foreground bearings."""
        background = self.estimate_background(frame, current_bg=current_bg)
        if background is not None:
            linked = self.link_target(frame, background)
            if linked is not None:
                return linked
        if allow_object_pnp:
            return self.object_link(frame)
        return None

    def link_target(self, frame, background):
        first_from_now, gray, mask, evidence = background
        object_support = self.verify_target(
            gray, mask, frame.depth_mm, first_from_now
        )
        if object_support is None:
            return None
        return (
            _orthonormalize_se3(np.linalg.inv(first_from_now)),
            dict(
                method="background_motion_verified_on_target",
                source_hash=self.evidence,
                target_hash=frame.evidence_hash,
                **evidence,
                **object_support,
            ),
        )

    def verify_target(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
        depth_mm: np.ndarray,
        pose: np.ndarray,
    ) -> dict | None:
        """Verify that current foreground RGB-D agrees with rigid motion `pose` (first_from_now)."""
        interior = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
        y, x = np.nonzero(
            interior & np.isfinite(depth_mm) & (depth_mm >= 80) & (depth_mm <= 4500)
        )
        if len(x) < 40:
            return None

        z_all = depth_mm[y, x].astype(np.float64) * 0.001
        z_med = float(np.median(z_all))
        z_band = min(0.18, max(0.045, 4.0 * float(np.median(np.abs(z_all - z_med)))))
        keep_z = np.abs(z_all - z_med) <= z_band
        x, y, z_all = x[keep_z], y[keep_z], z_all[keep_z]
        if len(x) < 36:
            return None

        indices = np.linspace(0, len(x) - 1, min(2048, len(x)), dtype=int)
        x, y, z_sub = x[indices], y[indices], z_all[indices]
        now = np.column_stack((x, y))
        xyz = transform(lift(now, z_sub, self.intrinsics), pose)
        uv = image_points(xyz, self.intrinsics)
        h, w = mask.shape
        i, j = np.rint(uv).astype(int).T
        on_sensor = (xyz[:, 2] > 0.05) & (i >= 0) & (i < w) & (j >= 0) & (j < h)
        if int(on_sensor.sum()) < 36:
            return None
        if not self.first_touches_edge and float(on_sensor.mean()) < 0.80:
            return None

        ic = np.clip(i, 0, w - 1)
        jc = np.clip(j, 0, h - 1)
        in_exact = on_sensor & (self.first_mask[jc, ic] > 0)
        in_near = on_sensor & (self.first_mask_dist[jc, ic] <= 3.0)

        # Distinguish closer occluders in reference view from observed background free space
        ref_z_m = self.first_depth[jc, ic].astype(np.float64) * 0.001
        occluded_in_ref = (
            on_sensor
            & (~in_exact)
            & (ref_z_m >= 0.08)
            & (ref_z_m < xyz[:, 2] - 0.018)
        )
        eval_rays = on_sensor if self.first_touches_edge else np.ones(len(x), dtype=bool)
        eval_rays = eval_rays & (~occluded_in_ref)
        if int(eval_rays.sum()) < 36:
            return None

        exact_rate = float(in_exact[eval_rays].mean())
        near_rate = float(in_near[eval_rays].mean())
        if not (exact_rate >= 0.80 or (exact_rate >= 0.58 and near_rate >= 0.88)):
            return None

        # Reject if projected points land in observed free space on the reference frame
        free_conflict = (
            on_sensor
            & (~in_near)
            & (ref_z_m > xyz[:, 2] + 0.025)
        )
        if float(free_conflict[eval_rays].mean()) >= 0.08:
            return None

        # Check metric Z agreement against any known reference foreground depths
        use = in_near
        if int(use.sum()) < 36:
            return None
        iu, ju, xu, yu, xyzu = ic[use], jc[use], x[use], y[use], xyz[use]
        real = self.first_depth[ju, iu].astype(np.float64) * 0.001
        known_fg = (self.first_mask[ju, iu] > 0) & (real >= 0.08) & (real <= 4.5)
        if int(np.count_nonzero(known_fg)) >= 10:
            if float(np.median(np.abs(xyzu[known_fg, 2] - real[known_fg]))) > 0.020:
                return None

        # Check visible reference silhouette coverage (blocks small sub-patch false locks)
        my_c, mx_c = np.nonzero(mask > 0)
        z_sil = np.where(
            (depth_mm[my_c, mx_c] >= 80) & (depth_mm[my_c, mx_c] <= 4500),
            depth_mm[my_c, mx_c].astype(np.float64) * 0.001,
            z_med,
        )
        q0_sil = transform(
            lift(np.column_stack((mx_c, my_c)), z_sil, self.intrinsics), pose
        )
        uv0_sil = image_points(q0_sil, self.intrinsics)
        u0_s, v0_s = np.rint(uv0_sil).astype(int).T
        in_s = (q0_sil[:, 2] > 0.05) & (u0_s >= 0) & (u0_s < w) & (v0_s >= 0) & (v0_s < h)
        if not np.any(in_s):
            return None
        proj_mask = np.zeros((h, w), dtype=np.uint8)
        proj_mask[v0_s[in_s], u0_s[in_s]] = 1
        proj_mask = cv2.morphologyEx(proj_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        proj_dist = cv2.distanceTransform(1 - proj_mask, cv2.DIST_L2, 3)

        fy0, fx0 = np.nonzero(self.first_mask > 0)
        if len(fx0) > 2048:
            sub0 = np.linspace(0, len(fx0) - 1, 2048, dtype=int)
            fx0, fy0 = fx0[sub0], fy0[sub0]
        z0_est = np.where(
            (self.first_depth[fy0, fx0] >= 80) & (self.first_depth[fy0, fx0] <= 4500),
            self.first_depth[fy0, fx0].astype(np.float64) * 0.001,
            float(np.median(xyzu[:, 2])),
        )
        cur_from_first = np.linalg.inv(pose)
        qt_ref = transform(
            lift(np.column_stack((fx0, fy0)), z0_est, self.intrinsics), cur_from_first
        )
        uvt_ref = image_points(qt_ref, self.intrinsics)
        ut_r, vt_r = np.rint(uvt_ref).astype(int).T
        in_t = (qt_ref[:, 2] > 0.05) & (ut_r >= 0) & (ut_r < w) & (vt_r >= 0) & (vt_r < h)
        utc, vtc = np.clip(ut_r, 0, w - 1), np.clip(vt_r, 0, h - 1)
        dt_m = depth_mm[vtc, utc].astype(np.float64) * 0.001
        occ_in_cur = (
            in_t & (mask[vtc, utc] == 0) & (dt_m >= 0.08) & (dt_m < qt_ref[:, 2] - 0.018)
        )
        expect_vis = in_t & (~occ_in_cur)
        if int(expect_vis.sum()) < 24:
            return None
        cov_visible = float(np.mean(proj_dist[fy0[expect_vis], fx0[expect_vis]] <= 4.0))
        if cov_visible < 0.70:
            return None

        # Validate photometric & shading agreement across disjoint spatial cells
        left, top, width, height = cv2.boundingRect(self.first_mask)
        cell = 3 * np.minimum(2, 3 * (ju - top) // max(1, height)) + np.minimum(
            2, 3 * (iu - left) // max(1, width)
        )
        corrs_strong = []
        corrs_mild = []
        occupied_cells = 0
        for group in np.unique(cell):
            select = cell == group
            if int(select.sum()) < 10:
                continue
            occupied_cells += 1
            previous = self.first_gray[ju[select], iu[select]].astype(np.float64)
            current = gray[yu[select], xu[select]].astype(np.float64)
            min_std = min(float(previous.std()), float(current.std()))
            if min_std >= 5.0:
                corrs_strong.append(float(np.corrcoef(previous, current)[0, 1]))
            if min_std >= 2.8:
                corrs_mild.append(float(np.corrcoef(previous, current)[0, 1]))

        if len(corrs_strong) >= 4:
            if (
                float(np.median(corrs_strong)) < 0.72
                or float(np.mean(np.array(corrs_strong) > 0.45)) < 0.75
            ):
                return None
            report_corrs = corrs_strong
        else:
            # Low-contrast physical surface (e.g. foam brick, smooth bowl, clamp):
            # require zero disagreement in any textured cell + multi-cell shading + tight silhouette
            if corrs_strong and (
                min(corrs_strong) <= 0.35 or float(np.median(corrs_strong)) < 0.68
            ):
                return None
            if (
                occupied_cells < 4
                or len(corrs_mild) < 3
                or float(np.median(corrs_mild)) < 0.68
                or float(np.mean(np.array(corrs_mild) > 0.45)) < 0.75
                or near_rate < 0.90
                or cov_visible < 0.78
            ):
                return None
            p_all = self.first_gray[ju, iu].astype(np.float64)
            c_all = gray[yu, xu].astype(np.float64)
            q25_p, med_p, q75_p = np.percentile(p_all, [25.0, 50.0, 75.0])
            q25_c, med_c, q75_c = np.percentile(c_all, [25.0, 50.0, 75.0])
            gain = float(np.clip((q75_c - q25_c) / max(4.0, q75_p - q25_p), 0.5, 2.2))
            if float(np.median(np.abs((p_all - med_p) * gain + med_c - c_all))) > 9.0:
                return None
            report_corrs = corrs_mild

        return dict(
            target_sample_count=int(len(xu)),
            target_mask_support=exact_rate,
            target_near_mask_support=near_rate,
            target_visible_coverage=cov_visible,
            target_photometric_regions=len(report_corrs),
            target_median_correlation=float(np.median(report_corrs)),
        )

    def object_link(self, frame):
        """Fallback: link via held-out foreground bearings + current measured foreground depth."""
        if self.first_norm_gray is None:
            self.first_norm_gray = _normalized_gray(self.first_rgb, self.first_mask)
            er0 = cv2.erode(self.first_mask, np.ones((3, 3), np.uint8))
            corners = cv2.goodFeaturesToTrack(self.first_norm_gray, 400, 0.002, 3, mask=er0)
            self._fg_corners_cache = None if corners is None else corners[:, 0]

        if self._fg_corners_cache is None or len(self._fg_corners_cache) < 24:
            return None
        mask = np.asarray(frame.mask > 0, dtype=np.uint8)
        z = frame.depth_mm.astype(np.float64) * 0.001
        if int(np.count_nonzero((mask > 0) & (z > 0.08) & (z <= 4.5))) < max(
            40, int(0.25 * mask.sum())
        ):
            return None

        current = _normalized_gray(frame.color_rgb, mask)
        dst = _measured_foreground_pixels(current, z, mask)
        if len(dst) < 28:
            return None

        first_box = np.asarray(cv2.boundingRect(self.first_mask), dtype=np.float32)
        current_box = np.asarray(cv2.boundingRect(mask), dtype=np.float32)
        shift = first_box[:2] - current_box[:2] + 0.5 * (first_box[2:] - current_box[2:])
        opts = dict(winSize=(19, 19), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        src, found, _ = cv2.calcOpticalFlowPyrLK(
            current, self.first_norm_gray, dst, (dst + shift).astype(np.float32), **opts
        )
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(
            self.first_norm_gray, current, src, dst.copy(), **opts
        )
        h, w = mask.shape
        u, v = np.rint(src).astype(int).T
        keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        keep &= self.first_mask[v.clip(0, h - 1), u.clip(0, w - 1)] > 0
        keep &= (
            (found.ravel() > 0)
            & (reverse.ravel() > 0)
            & (np.linalg.norm(back - dst, axis=1) < 0.75)
        )
        src, dst = src[keep], dst[keep]
        if len(src) < 28:
            return None
        if float(np.linalg.eigvalsh(np.cov(src.T))[0]) < 16.0:
            return None

        x, y = dst.astype(int).T
        points = lift(dst, z[y, x], self.intrinsics)
        cell = np.floor(src / 8.0).astype(int)
        held = (cell[:, 0] + 2 * cell[:, 1]) % 4 == 0
        if int((~held).sum()) < 16 or len(np.unique(cell[held], axis=0)) < 5:
            return None

        ok, r, t, inliers = cv2.solvePnPRansac(
            points[~held],
            src[~held],
            self.intrinsics,
            None,
            iterationsCount=160,
            reprojectionError=1.7,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 12:
            return None
        ids = np.flatnonzero(~held)[inliers.ravel()]
        r, t = cv2.solvePnPRefineLM(
            points[ids], src[ids], self.intrinsics, None, r, t
        )
        first_from_current = np.eye(4, dtype=np.float64)
        first_from_current[:3, :3] = cv2.Rodrigues(r)[0]
        first_from_current[:3, 3] = t.ravel()

        ang_deg = math.degrees(
            math.acos(np.clip((np.trace(first_from_current[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
        )
        ctr1 = points.mean(axis=0)
        ctr0 = transform(ctr1[None, :], first_from_current)[0]
        if ang_deg > 28.0 or float(np.linalg.norm(ctr1 - ctr0)) > 0.12:
            return None

        observed = transform(points, first_from_current)
        pixels = image_points(observed, self.intrinsics)
        error = np.linalg.norm(pixels - src, axis=1)
        validated = held & (observed[:, 2] > 0.05) & (error < 2.0)
        if (
            int(validated.sum()) < max(5, int(0.72 * held.sum()))
            or float(np.median(error[held])) > 1.15
            or float(np.quantile(error[held], 0.90)) > 1.85
            or len(np.unique(cell[validated], axis=0)) < 5
        ):
            return None

        u_k, v_k = np.rint(src).astype(int).T
        real = self.first_depth[v_k, u_k].astype(np.float64) * 0.001
        known = (real >= 0.08) & (real <= 4.5) & (error < 2.0)
        if int(known.sum()) >= 6 and float(np.median(np.abs(observed[known, 2] - real[known]))) > 0.015:
            return None

        return (
            _orthonormalize_se3(np.linalg.inv(first_from_current)),
            dict(
                method="held_out_bearings_with_later_measured_depth",
                source_hash=self.evidence,
                target_hash=frame.evidence_hash,
                fit_inliers=int(len(ids)),
                validation_points=int(held.sum()),
                validated_points=int(validated.sum()),
                median_validation_px=float(np.median(error[held])),
            ),
        )

    def verify_forward_gap(self, frame, *, current_bg=None):
        """Verify stationary target pose when current frame lacks foreground depth (`fg_d < 40`)."""
        if self._fg_surface_cache is None:
            er0 = cv2.erode(self.first_mask, np.ones((3, 3), np.uint8)) > 0
            fy, fx = np.nonzero(
                er0
                & np.isfinite(self.first_depth)
                & (self.first_depth >= 80)
                & (self.first_depth <= 4500)
            )
            if len(fx) < 80:
                self._fg_surface_cache = ()
            else:
                z0 = self.first_depth[fy, fx].astype(np.float64) * 0.001
                z0_med = float(np.median(z0))
                keep = np.abs(z0 - z0_med) <= min(
                    0.18, max(0.045, 4.0 * float(np.median(np.abs(z0 - z0_med))))
                )
                fx, fy, z0 = fx[keep], fy[keep], z0[keep]
                if len(fx) < 80:
                    self._fg_surface_cache = ()
                else:
                    sub = np.linspace(0, len(fx) - 1, min(1536, len(fx)), dtype=int)
                    uv0 = np.column_stack((fx[sub], fy[sub]))
                    xyz0 = lift(uv0, z0[sub], self.intrinsics)
                    z_map_m = self.first_depth.astype(np.float64) * 0.001
                    kp_uv = _measured_foreground_pixels(
                        self.first_gray, z_map_m, self.first_mask
                    )
                    if len(kp_uv) > 128:
                        kp_uv = kp_uv[np.linspace(0, len(kp_uv) - 1, 128, dtype=int)]
                    kp_ix = kp_uv[:, 0].astype(int) if len(kp_uv) else np.empty(0, int)
                    kp_iy = kp_uv[:, 1].astype(int) if len(kp_uv) else np.empty(0, int)
                    kp_xyz = (
                        lift(kp_uv, z_map_m[kp_iy, kp_ix], self.intrinsics)
                        if len(kp_uv)
                        else np.empty((0, 3), dtype=np.float64)
                    )
                    self._fg_surface_cache = (uv0, xyz0, kp_uv, kp_xyz)

        if not self._fg_surface_cache:
            return None
        mask = np.asarray(frame.mask > 0, dtype=np.uint8)
        if int(mask.sum()) < 150:
            return None

        background = self.estimate_background(frame, current_bg=current_bg)
        if background is None:
            return None
        first_from_now, gray, _, bg_evidence = background
        cur_from_first = _orthonormalize_se3(np.linalg.inv(first_from_now))

        uv0, xyz0, kp_uv, kp_xyz = self._fg_surface_cache
        q_cur = transform(xyz0, cur_from_first)
        uv_cur = image_points(q_cur, self.intrinsics)
        h, w = mask.shape
        u_c, v_c = np.rint(uv_cur).astype(int).T
        on_s = (q_cur[:, 2] > 0.05) & (u_c >= 0) & (u_c < w) & (v_c >= 0) & (v_c < h)
        if int(on_s.sum()) < 64:
            return None
        uc, vc = np.clip(u_c, 0, w - 1), np.clip(v_c, 0, h - 1)
        cur_dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
        in_exact = on_s & (mask[vc, uc] > 0)
        in_near = on_s & (cur_dist[vc, uc] <= 3.0)
        d_cur_m = frame.depth_mm[vc, uc].astype(np.float64) * 0.001
        occ_cur = on_s & (~in_exact) & (d_cur_m >= 0.08) & (d_cur_m < q_cur[:, 2] - 0.018)
        vis = on_s & (~occ_cur)
        if int(vis.sum()) < 48:
            return None
        if float(in_near[vis].mean()) < 0.88 or float(in_exact[vis].mean()) < 0.72:
            return None
        free_conf = on_s & (~in_near) & (d_cur_m > q_cur[:, 2] + 0.025)
        if float(free_conf[vis].mean()) >= 0.08:
            return None

        # Check LK optical flow agreement against camera-predicted foreground positions
        if len(kp_uv) < 16:
            return None
        kp_pred = image_points(transform(kp_xyz, cur_from_first), self.intrinsics).astype(
            np.float32
        )
        opts = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        lk_dst, fw, _ = cv2.calcOpticalFlowPyrLK(
            self.first_gray, gray, kp_uv, kp_pred.copy(), **opts
        )
        lk_back, rv, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.first_gray, lk_dst, kp_uv.copy(), **opts
        )
        lk_x, lk_y = np.rint(lk_dst).astype(int).T
        lk_ok = (
            (fw.ravel() > 0)
            & (rv.ravel() > 0)
            & (np.linalg.norm(lk_back - kp_uv, axis=1) < 1.0)
            & (lk_x >= 0)
            & (lk_x < w)
            & (lk_y >= 0)
            & (lk_y < h)
        )
        lk_xc, lk_yc = np.clip(lk_x, 0, w - 1), np.clip(lk_y, 0, h - 1)
        lk_ok &= mask[lk_yc, lk_xc] > 0
        if int(lk_ok.sum()) < 12:
            return None
        pred_disp = np.linalg.norm(lk_dst[lk_ok] - kp_pred[lk_ok], axis=1)
        if float(np.median(pred_disp)) > 1.5 or float(np.quantile(pred_disp, 0.85)) > 2.4:
            return None

        # Multi-cell photometric correlation check (0.8px pre-blur avoids subpixel aliasing on crisp edges)
        use = in_near
        left, top, bw, bh = cv2.boundingRect(self.first_mask)
        iu, ju = uv0[use, 0].astype(int), uv0[use, 1].astype(int)
        xu, yu = uc[use], vc[use]
        cell = 3 * np.minimum(2, 3 * (ju - top) // max(1, bh)) + np.minimum(
            2, 3 * (iu - left) // max(1, bw)
        )
        ref_blur = cv2.GaussianBlur(self.first_gray, (3, 3), 0.8)
        cur_blur = cv2.GaussianBlur(gray, (3, 3), 0.8)
        corrs = []
        for g in np.unique(cell):
            s = cell == g
            if int(s.sum()) < 10:
                continue
            p_v = ref_blur[ju[s], iu[s]].astype(np.float64)
            c_v = cur_blur[yu[s], xu[s]].astype(np.float64)
            if min(float(p_v.std()), float(c_v.std())) >= 3.0:
                corrs.append(float(np.corrcoef(p_v, c_v)[0, 1]))
        if len(corrs) < 3 or float(np.median(corrs)) < 0.72:
            return None

        return (
            cur_from_first,
            dict(
                method="forward_measured_surface_verified_on_camera_motion",
                source_hash=self.evidence,
                target_hash=frame.evidence_hash,
                lk_verified_points=int(lk_ok.sum()),
                median_lk_prediction_px=float(np.median(pred_disp)),
                **bg_evidence,
            ),
        )
