"""Deterministic, calibrated Plane-2 ROI appearance, similarity, surface-keypoint, and symbol analysis.

Pure NumPy + OpenCV geometry/photometry with zero neural-network dependencies and zero task verbs.
Every analyzer fails closed to ``"unknown"`` when an ROI is occluded, invalid-depth masked,
below minimum pixel resolution, low-contrast, or blurred.
"""

from __future__ import annotations

import base64
from functools import lru_cache
import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from evidencescene.volumetric.graph_types import _fast_lab_signature, _lab_similarity, dominant_color_from_lab


def _decode_reference_rgb_patch(ref: Any) -> np.ndarray | None:
    """Accept a base64 PNG/JPEG string, an ``(H, W, 3)`` array/list, or a flat ``[R, G, B]`` color."""
    if ref is None:
        return None
    if isinstance(ref, str):
        raw_s = ref.strip()
        if not raw_s:
            return None
        if "," in raw_s and raw_s.startswith("data:"):
            raw_s = raw_s.split(",", 1)[1]
        try:
            buf = base64.b64decode(raw_s, validate=True)
            bgr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            return None
    try:
        arr = np.asarray(ref)
    except Exception:
        return None
    if arr.size == 0:
        return None
    if arr.ndim == 1 and arr.shape[0] == 3:
        rgb = np.clip(arr.astype(np.float64), 0.0, 255.0).astype(np.uint8)
        return rgb.reshape(1, 1, 3)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return np.ascontiguousarray(np.clip(arr[:, :, :3], 0, 255), dtype=np.uint8)
    return None


def _structural_patch_similarity(crop_rgb: np.ndarray, ref_rgb: np.ndarray) -> float | None:
    if crop_rgb.ndim != 3 or ref_rgb.ndim != 3:
        return None
    if min(crop_rgb.shape[:2]) < 8 or min(ref_rgb.shape[:2]) < 8:
        return None
    g1 = cv2.resize(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g2 = cv2.resize(cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _zncc(a: np.ndarray, b: np.ndarray) -> float | None:
        a0 = a - float(a.mean())
        b0 = b - float(b.mean())
        na = float(np.linalg.norm(a0))
        nb = float(np.linalg.norm(b0))
        if na < 1e-4 and nb < 1e-4:
            return None
        if na < 1e-4 or nb < 1e-4:
            return 0.0
        return float(np.clip((float(np.sum(a0 * b0)) / (na * nb) + 1.0) * 0.5, 0.0, 1.0))

    int_sim = _zncc(g1, g2)
    gx1, gy1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3)
    gx2, gy2 = cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3)
    mag_sim = _zncc(np.hypot(gx1, gy1), np.hypot(gx2, gy2))
    if int_sim is None and mag_sim is None:
        return None
    if int_sim is None:
        return mag_sim
    if mag_sim is None:
        return int_sim
    return float(0.55 * int_sim + 0.45 * mag_sim)


def compute_reference_similarity(
    crop_rgb: np.ndarray,
    roi_mean_lab: tuple[float, float, float] | None,
    roi_lab_hist: tuple[float, ...] | None,
    *,
    observability: str,
    reference_rgb_patch: Any | None = None,
    reference_lab: Sequence[float] | None = None,
) -> dict[str, Any] | None:
    """Compare a calibrated ROI against an optional reference RGB patch or Lab descriptor."""
    if reference_rgb_patch is None and reference_lab is None:
        return None
    if observability == "unknown" or roi_mean_lab is None or roi_lab_hist is None:
        return {
            "status": "unknown",
            "score": None,
            "color_similarity": None,
            "structural_similarity": None,
            "lab_distance": None,
            "reason": "roi_unobservable_or_occluded",
        }

    ref_img = _decode_reference_rgb_patch(reference_rgb_patch)
    if ref_img is not None:
        ref_mean, ref_hist = _fast_lab_signature(ref_img)
        color_sim = _lab_similarity(roi_mean_lab, roi_lab_hist, ref_mean, ref_hist)
        lab_dist = math.sqrt(
            sum((float(a) - float(b)) ** 2 for a, b in zip(roi_mean_lab, ref_mean))
        )
        struct_sim = _structural_patch_similarity(crop_rgb, ref_img)
        score = color_sim if struct_sim is None else (0.55 * color_sim + 0.45 * struct_sim)
        return {
            "status": "verified",
            "score": round(float(score), 4),
            "color_similarity": round(float(color_sim), 4),
            "structural_similarity": None if struct_sim is None else round(float(struct_sim), 4),
            "lab_distance": round(float(lab_dist), 3),
            "reason": "",
        }

    if reference_lab is not None and len(reference_lab) >= 3:
        ref_l = (float(reference_lab[0]), float(reference_lab[1]), float(reference_lab[2]))
        if not all(math.isfinite(v) for v in ref_l):
            return {"status": "unknown", "score": None, "color_similarity": None, "structural_similarity": None, "lab_distance": None, "reason": "invalid_reference_lab"}
        lab_dist = math.sqrt(
            0.35 * (roi_mean_lab[0] - ref_l[0]) ** 2
            + (roi_mean_lab[1] - ref_l[1]) ** 2
            + (roi_mean_lab[2] - ref_l[2]) ** 2
        )
        color_sim = float(np.clip(1.0 - lab_dist / 72.0, 0.0, 1.0))
        return {
            "status": "verified",
            "score": round(color_sim, 4),
            "color_similarity": round(color_sim, 4),
            "structural_similarity": None,
            "lab_distance": round(lab_dist, 3),
            "reason": "",
        }

    return {
        "status": "unknown",
        "score": None,
        "color_similarity": None,
        "structural_similarity": None,
        "lab_distance": None,
        "reason": "invalid_reference_patch",
    }


def extract_surface_keypoints(
    crop_rgb: np.ndarray,
    crop_depth: np.ndarray | None,
    valid_roi: np.ndarray | None,
    *,
    u0: int,
    v0: int,
    view: Any,
    observability: str,
    max_keypoints: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Extract deterministic 2D/3D surface contour corners and interior texture corners."""
    h, w = crop_rgb.shape[:2]
    if observability == "unknown" or min(h, w) < 12:
        return [], [], "unknown"

    active_mask = np.ones((h, w), dtype=np.bool_) if valid_roi is None else np.asarray(valid_roi, dtype=np.bool_)
    if int(np.count_nonzero(active_mask)) < 24:
        return [], [], "unknown"

    # Build foreground surface mask via Lab deviation from ROI border median (+ depth foreground if available)
    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.zeros((h, w), dtype=np.bool_)
    bw = max(1, min(2, min(h, w) // 8))
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    border_active = border & active_mask
    bg_lab = np.median(lab[border_active], axis=0) if np.count_nonzero(border_active) >= 8 else np.median(lab[active_mask], axis=0)
    lab_dist = np.linalg.norm(lab - bg_lab.reshape(1, 1, 3), axis=2)

    fg_mask = np.zeros((h, w), dtype=np.bool_)
    valid_dists = lab_dist[active_mask]
    if valid_dists.size > 0 and float(np.percentile(valid_dists, 95)) >= 14.0:
        d_u8 = np.clip(lab_dist * 2.0, 0.0, 255.0).astype(np.uint8)
        otsu_t, _ = cv2.threshold(d_u8[active_mask], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        eff_t = max(14.0, float(otsu_t) * 0.5)
        fg_mask = active_mask & (lab_dist >= eff_t)

    if crop_depth is not None and valid_roi is not None and np.count_nonzero(border_active) >= 8:
        bg_z = float(np.median(crop_depth[border_active]))
        depth_fg = active_mask & (crop_depth > 1e-4) & ((bg_z - crop_depth) >= 0.008)
        if np.count_nonzero(depth_fg) >= 24:
            fg_mask = fg_mask | depth_fg

    kps_2d: list[dict[str, Any]] = []
    if np.count_nonzero(fg_mask) >= 24:
        fg_u8 = fg_mask.astype(np.uint8) * 255
        kernel = np.ones((3, 3), dtype=np.uint8)
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, kernel)
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours[:2]:
            area = float(cv2.contourArea(cnt))
            if area < 24.0:
                continue
            peri = float(cv2.arcLength(cnt, True))
            if peri < 12.0:
                continue
            approx = cv2.approxPolyDP(cnt, max(2.0, 0.025 * peri), True).reshape(-1, 2)
            n_pts = len(approx)
            if n_pts < 3:
                continue
            for idx in range(n_pts):
                p_prev = approx[(idx - 1) % n_pts].astype(np.float64)
                p_cur = approx[idx].astype(np.float64)
                p_next = approx[(idx + 1) % n_pts].astype(np.float64)
                v1 = p_prev - p_cur
                v2 = p_next - p_cur
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 < 1e-3 or n2 < 1e-3:
                    continue
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                ang_deg = math.degrees(math.acos(cos_a))
                # Sharp convex/concave corners (< 155 deg)
                if ang_deg > 158.0:
                    continue
                sharpness = float(np.clip((180.0 - ang_deg) / 180.0, 0.0, 1.0))
                kps_2d.append(
                    {
                        "uv_px": [round(float(u0 + p_cur[0]), 2), round(float(v0 + p_cur[1]), 2)],
                        "kind": "contour_corner",
                        "response": round(sharpness, 4),
                    }
                )

    # Supplement with Shi-Tomasi surface corners on valid texture
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    mask_u8 = active_mask.astype(np.uint8) * 255
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max(4, int(max_keypoints)),
        qualityLevel=0.05,
        minDistance=max(4, min(h, w) // 10),
        mask=mask_u8,
        blockSize=3,
    )
    if corners is not None:
        for pt in corners.reshape(-1, 2):
            uf, vf = float(u0 + pt[0]), float(v0 + pt[1])
            if any(math.hypot(uf - k["uv_px"][0], vf - k["uv_px"][1]) < 4.5 for k in kps_2d):
                continue
            kps_2d.append(
                {
                    "uv_px": [round(uf, 2), round(vf, 2)],
                    "kind": "surface_corner",
                    "response": 0.5,
                }
            )

    kps_2d.sort(key=lambda k: (0 if k["kind"] == "contour_corner" else 1, -float(k["response"]), k["uv_px"][0], k["uv_px"][1]))
    kps_2d = kps_2d[: max(1, int(max_keypoints))]

    # Back-project keypoints to calibrated 3D world coordinates ONLY when local depth is valid
    kps_3d: list[dict[str, Any]] = []
    if crop_depth is not None and valid_roi is not None and kps_2d:
        fx, fy, cx, cy = view.intrinsics_tuple
        for kp in kps_2d:
            uf, vf = float(kp["uv_px"][0]), float(kp["uv_px"][1])
            lu, lv = int(round(uf - u0)), int(round(vf - v0))
            y_lo, y_hi = max(0, lv - 2), min(h, lv + 3)
            x_lo, x_hi = max(0, lu - 2), min(w, lu + 3)
            patch_v = valid_roi[y_lo:y_hi, x_lo:x_hi]
            if not np.any(patch_v):
                continue
            patch_d = crop_depth[y_lo:y_hi, x_lo:x_hi][patch_v]
            patch_d = patch_d[np.isfinite(patch_d) & (patch_d > 1e-4)]
            if patch_d.size == 0:
                continue
            # Prefer near/foreground surface depth (p25) at contour boundaries so we stay on the object rather than table behind it
            z_m = float(np.percentile(patch_d, 25.0)) if kp["kind"] == "contour_corner" else float(np.median(patch_d))
            xc = (uf - cx) * z_m / fx
            yc = (vf - cy) * z_m / fy
            p_cam = np.array([xc, -yc, -z_m], dtype=np.float64) if getattr(view, "camera_convention", "opencv") == "opengl" else np.array([xc, yc, z_m], dtype=np.float64)
            w_pt = view._rot_wc() @ p_cam + np.asarray(view.camera_position_m, dtype=np.float64)
            if not np.all(np.isfinite(w_pt)):
                continue
            kps_3d.append(
                {
                    "xyz_m": [round(float(w_pt[0]), 5), round(float(w_pt[1]), 5), round(float(w_pt[2]), 5)],
                    "uv_px": list(kp["uv_px"]),
                    "kind": kp["kind"],
                    "response": kp["response"],
                    "depth_m": round(z_m, 5),
                }
            )

    kp_status = "verified" if kps_2d else "unknown"
    return kps_2d, kps_3d, kp_status


_SYMBOL_ALPHABET = "0123456789+-=XO"


def _normalize_glyph_bitmap(binary_patch: np.ndarray, size_wh: tuple[int, int] = (20, 28)) -> np.ndarray:
    """Aspect-preserving centered glyph normalization for deterministic ZNCC template matching."""
    tw, th = size_wh
    ys, xs = np.nonzero(binary_patch > 0)
    if ys.size == 0:
        return np.zeros((th, tw), dtype=np.float32)
    crop = binary_patch[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    ch, cw = crop.shape
    pad = 2
    inner_w, inner_h = max(1, tw - 2 * pad), max(1, th - 2 * pad)
    scale = min(float(inner_w) / float(max(1, cw)), float(inner_h) / float(max(1, ch)))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw), dtype=np.float32)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    # Slight blur makes ZNCC tolerant to 1px stroke width differences
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.6)
    c0 = canvas - float(canvas.mean())
    nrm = float(np.linalg.norm(c0))
    return (c0 / nrm) if nrm > 1e-6 else np.zeros((th, tw), dtype=np.float32)


@lru_cache(maxsize=1)
def _canonical_symbol_templates() -> tuple[tuple[str, np.ndarray, float], ...]:
    """Render canonical OpenCV sans-serif + 7-segment templates for digits and basic symbols."""
    templates: list[tuple[str, np.ndarray, float]] = []
    fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX)
    for ch in _SYMBOL_ALPHABET:
        for font in fonts:
            for thick in (1, 2, 3):
                canvas = np.zeros((64, 64), dtype=np.uint8)
                cv2.putText(canvas, ch, (10, 48), font, 1.25, 255, thick, cv2.LINE_AA)
                ys, xs = np.nonzero(canvas > 64)
                if ys.size == 0:
                    continue
                aspect = float(xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)
                templates.append((ch, _normalize_glyph_bitmap((canvas > 64).astype(np.uint8) * 255), aspect))
    # 7-segment digital LCD templates for 0-9
    seg_bits = {
        "0": (1, 1, 1, 1, 1, 1, 0),
        "1": (0, 1, 1, 0, 0, 0, 0),
        "2": (1, 1, 0, 1, 1, 0, 1),
        "3": (1, 1, 1, 1, 0, 0, 1),
        "4": (0, 1, 1, 0, 0, 1, 1),
        "5": (1, 0, 1, 1, 0, 1, 1),
        "6": (1, 0, 1, 1, 1, 1, 1),
        "7": (1, 1, 1, 0, 0, 0, 0),
        "8": (1, 1, 1, 1, 1, 1, 1),
        "9": (1, 1, 1, 1, 0, 1, 1),
    }
    for ch, bits in seg_bits.items():
        c = np.zeros((48, 32), dtype=np.uint8)
        t = 4
        if bits[0]: c[4 : 4 + t, 6:26] = 255
        if bits[1]: c[6:23, 26 - t : 26] = 255
        if bits[2]: c[25:42, 26 - t : 26] = 255
        if bits[3]: c[44 - t : 44, 6:26] = 255
        if bits[4]: c[25:42, 6 : 6 + t] = 255
        if bits[5]: c[6:23, 6 : 6 + t] = 255
        if bits[6]: c[22 : 22 + t, 6:26] = 255
        ys, xs = np.nonzero(c > 0)
        aspect = float(xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)
        templates.append((ch, _normalize_glyph_bitmap(c), aspect))
    return tuple(templates)


def read_roi_symbols(
    crop_rgb: np.ndarray,
    *,
    observability: str,
    min_dim_px: int = 16,
    min_contrast: float = 35.0,
    min_sharpness_ratio: float = 0.72,
    min_confidence: float = 0.56,
) -> dict[str, Any]:
    """Fail-closed calibrated printed-symbol/digit readout on a crisp ROI crop."""
    h, w = crop_rgb.shape[:2]
    if observability == "unknown" or min(h, w) < int(min_dim_px):
        return {
            "status": "unknown",
            "text": None,
            "confidence": 0.0,
            "symbols": [],
            "reason": "roi_occluded_or_low_resolution",
        }
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    p05, p95 = float(np.percentile(gray, 5.0)), float(np.percentile(gray, 95.0))
    contrast = p95 - p05
    if contrast < float(min_contrast):
        return {
            "status": "unknown",
            "text": None,
            "confidence": 0.0,
            "symbols": [],
            "reason": "insufficient_contrast",
        }

    # Fail-closed blur / defocus check via contrast-normalized edge sharpness and Laplacian variance
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edge_ratio = float(np.percentile(grad_mag, 99.0)) / max(contrast, 1.0)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if edge_ratio < float(min_sharpness_ratio) or lap_var < 25.0:
        return {
            "status": "unknown",
            "text": None,
            "confidence": 0.0,
            "symbols": [],
            "reason": "roi_blurred_or_out_of_focus",
        }

    # Determine ink polarity (ink occupies strictly less area than background)
    otsu_v, bw_light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw_dark = 255 - bw_light
    frac_light = float(np.mean(bw_light > 0))
    frac_dark = float(np.mean(bw_dark > 0))
    ink = bw_dark if (0.005 <= frac_dark <= frac_light) else bw_light
    if not (0.005 <= float(np.mean(ink > 0)) <= 0.60):
        return {
            "status": "unknown",
            "text": None,
            "confidence": 0.0,
            "symbols": [],
            "reason": "no_printable_foreground_detected",
        }

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    for idx in range(1, num_labels):
        bx, by, bw_c, bh_c, area = [int(v) for v in stats[idx]]
        if area < 10 or max(bw_c, bh_c) < 7:
            continue
        # Reject full-frame borders
        if bw_c > int(0.92 * w) and bh_c > int(0.92 * h):
            continue
        boxes.append((bx, by, bx + bw_c, by + bh_c))

    if not boxes:
        return {
            "status": "unknown",
            "text": None,
            "confidence": 0.0,
            "symbols": [],
            "reason": "no_symbol_components_detected",
        }

    # Merge vertically aligned strokes belonging to the same glyph (e.g. '=')
    boxes.sort(key=lambda b: (b[0], b[1]))
    merged: list[list[int]] = []
    for bx0, by0, bx1, by1 in boxes:
        if merged:
            px0, py0, px1, py1 = merged[-1]
            inter_x = min(bx1, px1) - max(bx0, px0)
            min_w = max(1, min(bx1 - bx0, px1 - px0))
            if inter_x >= 0.55 * min_w:
                merged[-1] = [min(px0, bx0), min(py0, by0), max(px1, bx1), max(py1, by1)]
                continue
        merged.append([bx0, by0, bx1, by1])

    templates = _canonical_symbol_templates()
    symbols_out: list[dict[str, Any]] = []
    confs: list[float] = []
    for bx0, by0, bx1, by1 in merged[:16]:
        patch = ink[by0:by1, bx0:bx1]
        aspect = float(bx1 - bx0) / float(max(1, by1 - by0))
        norm_p = _normalize_glyph_bitmap(patch)
        if float(np.linalg.norm(norm_p)) < 1e-3:
            continue
        best_ch = ""
        best_sc = -1.0
        for ch, tmpl, t_aspect in templates:
            # Penalize severe aspect-ratio mismatch (e.g. '-' vs '1' or '0')
            ar_pen = abs(math.log(max(aspect, 0.08) / max(t_aspect, 0.08)))
            if ar_pen > 0.85:
                continue
            sc = float(np.sum(norm_p * tmpl)) - 0.12 * ar_pen
            if sc > best_sc:
                best_sc = sc
                best_ch = ch
        if best_sc < float(min_confidence) or not best_ch:
            return {
                "status": "unknown",
                "text": None,
                "confidence": round(max(0.0, best_sc), 4),
                "symbols": [],
                "reason": "symbol_confidence_below_threshold",
            }
        symbols_out.append(
            {
                "char": best_ch,
                "confidence": round(float(best_sc), 4),
                "bbox_local_px": [bx0, by0, bx1, by1],
            }
        )
        confs.append(float(best_sc))

    if not symbols_out:
        return {"status": "unknown", "text": None, "confidence": 0.0, "symbols": [], "reason": "no_recognized_symbols"}

    return {
        "status": "verified",
        "text": "".join(s["char"] for s in symbols_out),
        "confidence": round(float(min(confs)), 4),
        "symbols": symbols_out,
        "reason": "",
    }


def analyze_calibrated_roi(
    view: Any,
    *,
    u0: int,
    v0: int,
    u1: int,
    v1: int,
    valid_roi: np.ndarray,
    valid_depth_fraction: float,
    reference_rgb_patch: Any | None = None,
    reference_lab: Sequence[float] | None = None,
    read_symbols: bool = False,
    max_keypoints: int = 12,
) -> dict[str, Any]:
    """Compute calibrated task-neutral appearance, similarity, surface keypoints, and optional symbol readout."""
    rgb_full = getattr(view, "rgb", None)
    if rgb_full is None:
        return {
            "observability": "unknown",
            "mean_lab": None,
            "dominant_color": "unknown",
            "reference_similarity": (
                {"status": "unknown", "score": None, "color_similarity": None, "structural_similarity": None, "lab_distance": None, "reason": "rgb_unavailable"}
                if (reference_rgb_patch is not None or reference_lab is not None)
                else None
            ),
            "surface_keypoints_2d": [],
            "surface_keypoints_3d_m": [],
            "keypoints_status": "unknown",
            "symbol_readout": (
                {"status": "unknown", "text": None, "confidence": 0.0, "symbols": [], "reason": "rgb_unavailable"}
                if read_symbols
                else None
            ),
        }

    crop_rgb = np.asarray(rgb_full[v0:v1, u0:u1], dtype=np.uint8)
    if crop_rgb.ndim == 2:
        crop_rgb = np.repeat(crop_rgb[:, :, None], 3, axis=2)
    elif crop_rgb.ndim == 3 and crop_rgb.shape[2] >= 3:
        crop_rgb = crop_rgb[:, :, :3]
    h, w = crop_rgb.shape[:2]

    # Respect caller exclude_mask if attached to view
    ex_mask = getattr(view, "exclude_mask", None)
    unexcluded = np.ones((h, w), dtype=np.bool_)
    if ex_mask is not None:
        unexcluded &= ~np.asarray(ex_mask[v0:v1, u0:u1], dtype=np.bool_)

    # Detect occluded/invalid ROI: if frame carries valid_mask or metric depth elsewhere yet ROI has <5% valid pixels -> occluded!
    full_valid = view.effective_valid_mask()
    frame_has_depth = bool(np.any(full_valid))
    unexcluded_frac = float(np.mean(unexcluded)) if unexcluded.size > 0 else 0.0

    if min(h, w) < 8 or unexcluded_frac < 0.05 or (frame_has_depth and float(valid_depth_fraction) < 0.05):
        observability = "unknown"
    elif frame_has_depth and float(valid_depth_fraction) < 0.45:
        observability = "partial"
    else:
        observability = "verified"

    mean_lab_out: list[float] | None = None
    mean_lab_t: tuple[float, float, float] | None = None
    lab_hist_t: tuple[float, ...] | None = None
    dom_color = "unknown"

    if observability != "unknown":
        sample_mask = (valid_roi & unexcluded) if (frame_has_depth and np.count_nonzero(valid_roi & unexcluded) >= 16) else unexcluded
        if np.count_nonzero(sample_mask) >= 16:
            mean_lab_t, lab_hist_t = _fast_lab_signature(crop_rgb[sample_mask])
            mean_lab_out = [round(float(v), 3) for v in mean_lab_t]
            dom_color = dominant_color_from_lab(mean_lab_t)
        else:
            observability = "unknown"

    ref_sim = compute_reference_similarity(
        crop_rgb,
        mean_lab_t,
        lab_hist_t,
        observability=observability,
        reference_rgb_patch=reference_rgb_patch,
        reference_lab=reference_lab,
    )

    crop_depth = np.asarray(view.depth_m[v0:v1, u0:u1], dtype=np.float64) if getattr(view, "depth_m", None) is not None else None
    kps_2d, kps_3d, kp_status = extract_surface_keypoints(
        crop_rgb,
        crop_depth,
        (valid_roi & unexcluded) if frame_has_depth else unexcluded,
        u0=u0,
        v0=v0,
        view=view,
        observability=observability,
        max_keypoints=max_keypoints,
    )

    sym_out = read_roi_symbols(crop_rgb, observability=observability) if read_symbols else None

    return {
        "observability": observability,
        "mean_lab": mean_lab_out,
        "dominant_color": dom_color,
        "reference_similarity": ref_sim,
        "surface_keypoints_2d": kps_2d,
        "surface_keypoints_3d_m": kps_3d,
        "keypoints_status": kp_status,
        "symbol_readout": sym_out,
    }
