"""Optional ONNX Runtime adapter for NVIDIA C-Fast-FoundationStereo with fail-closed valid_mask gating.

Uses NVIDIA's commercially licensed ``nvidia/C-Fast-FoundationStereo`` ONNX export
(NVIDIA Open Model Agreement) via ONNX Runtime without importing any research-only
upstream PyTorch source code.

Fail-closed safety for EvidenceScene:
  Neural stereo models predict smooth disparity even inside binocularly occluded shadows
  and non-overlapping borders. ``disparity_to_depth_and_valid_mask`` gates every output
  pixel through:
    1. Non-overlapping border removal (``u - disparity_px < 0`` when ``remove_invisible=True``),
    2. Batched Left-Right consistency validation (``|d_L(u) - d_R(u - d_L)| <= lr_max_diff_px``)
       when ``check_lr_consistency=True``, rejecting ~99% of binocularly occluded pixels,
    3. Disparity-discontinuity flying-pixel suppression (``max(|d_x|, |d_y|) <= max_disparity_grad_px``),
    4. Physical metric depth clamping ``[min_depth_m, max_depth_m]``.
  Invalid pixels are emitted with ``depth_m = 0.0`` and ``valid_mask = False`` so
  EvidenceScene preserves honest fail-closed ``unknown`` verdicts in unobserved regions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

DEFAULT_STEREO_REPO_ID = "nvidia/C-Fast-FoundationStereo"
DEFAULT_STEREO_ONNX_FILENAME = "onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


@dataclass(frozen=True)
class StereoDepthResult:
    """Metric stereo depth + explicit fail-closed validity mask produced from a rectified pair."""

    disparity_px: np.ndarray  # float32 (H, W)
    depth_m: np.ndarray  # float32 (H, W), 0.0 where valid_mask is False
    valid_mask: np.ndarray  # bool (H, W)
    lr_error_px: np.ndarray | None  # float32 (H, W) when check_lr_consistency=True
    valid_fraction: float
    latency_ms: float
    provider: str
    model_id: str


def _coerce_rgb_u8(image: np.ndarray) -> np.ndarray:
    """Accept `(H, W)` grayscale/IR or `(H, W, 3)` RGB uint8/float and return contiguous `(H, W, 3)` float32 in [0, 255]."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W) grayscale/IR or (H, W, 3) RGB stereo image, got shape {arr.shape}")
    arr_f = arr.astype(np.float32, copy=False)
    if arr.dtype != np.uint8 and np.isfinite(arr_f).all() and float(arr_f.max(initial=0.0)) <= 1.001:
        arr_f = arr_f * 255.0
    return np.clip(arr_f, 0.0, 255.0)


def prepare_stereo_pair_imagenet(
    left_img: np.ndarray,
    right_img: np.ndarray,
    *,
    pad_multiple: int = 32,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Normalize a rectified stereo pair to ImageNet NCHW float32 and edge-pad to a multiple of `pad_multiple`."""
    l_rgb = _coerce_rgb_u8(left_img)
    r_rgb = _coerce_rgb_u8(right_img)
    if l_rgb.shape != r_rgb.shape:
        raise ValueError(f"Left/right stereo shape mismatch: {l_rgb.shape} vs {r_rgb.shape}")
    h, w = int(l_rgb.shape[0]), int(l_rgb.shape[1])
    if pad_multiple > 1:
        pad_h = (pad_multiple - (h % pad_multiple)) % pad_multiple
        pad_w = (pad_multiple - (w % pad_multiple)) % pad_multiple
        if pad_h > 0 or pad_w > 0:
            l_rgb = np.pad(l_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            r_rgb = np.pad(r_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    l_nchw = (np.transpose(l_rgb / 255.0, (2, 0, 1))[None, ...] - _IMAGENET_MEAN) / _IMAGENET_STD
    r_nchw = (np.transpose(r_rgb / 255.0, (2, 0, 1))[None, ...] - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(l_nchw, dtype=np.float32), np.ascontiguousarray(r_nchw, dtype=np.float32), (h, w)


def disparity_to_depth_and_valid_mask(
    disparity_left_px: np.ndarray,
    *,
    fx_px: float,
    baseline_m: float,
    disparity_right_px: np.ndarray | None = None,
    min_disparity_px: float = 0.5,
    min_depth_m: float = 0.05,
    max_depth_m: float = 4.0,
    remove_invisible: bool = True,
    lr_max_diff_px: float = 1.5,
    max_disparity_grad_px: float | None = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Convert rectified stereo disparity into metric `(depth_m, valid_mask, lr_error_px)` with fail-closed gating.

    Parameters
    ----------
    disparity_left_px:
        Dense disparity map `(H, W)` in pixels for the left rectified view (`u_R = u_L - d`).
    fx_px:
        Rectified horizontal focal length in pixels (`> 0`).
    baseline_m:
        Rectified stereo baseline in meters (`> 0`).
    disparity_right_px:
        Optional right-view disparity map `(H, W)` (`u_L = u_R + d_R`) for left-right consistency gating.
    remove_invisible:
        When True, masks out pixels whose stereo correspondence falls outside the right image (`u - d < 0`).
    lr_max_diff_px:
        Maximum allowed `|d_L(v, u) - d_R(v, round(u - d_L))|` when `disparity_right_px` is supplied.
    max_disparity_grad_px:
        Maximum allowed 1-pixel disparity jump (`max(|d_x|, |d_y|)`); suppresses flying pixels at depth edges.
    """
    if not (math.isfinite(float(fx_px)) and float(fx_px) > 0.0):
        raise ValueError(f"fx_px must be positive and finite, got {fx_px}")
    if not (math.isfinite(float(baseline_m)) and float(baseline_m) > 0.0):
        raise ValueError(f"baseline_m must be positive and finite, got {baseline_m}")

    disp_l = np.asarray(disparity_left_px, dtype=np.float32)
    if disp_l.ndim != 2:
        raise ValueError(f"Expected 2D disparity map (H, W), got shape {disp_l.shape}")
    h, w = disp_l.shape

    finite_d = np.isfinite(disp_l)
    safe_d = np.where(finite_d & (disp_l > 1e-4), disp_l, 1.0)
    raw_depth = (float(fx_px) * float(baseline_m)) / safe_d

    valid = (
        finite_d
        & (disp_l >= float(min_disparity_px))
        & (raw_depth >= float(min_depth_m))
        & (raw_depth <= float(max_depth_m))
    )

    u_grid = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    u_right = u_grid - np.where(finite_d, disp_l, 0.0)
    if remove_invisible:
        valid &= (u_right >= 0.0) & (u_right <= float(w - 1))

    lr_err: np.ndarray | None = None
    if disparity_right_px is not None:
        disp_r = np.asarray(disparity_right_px, dtype=np.float32)
        if disp_r.shape != (h, w):
            raise ValueError(f"disparity_right_px shape {disp_r.shape} mismatches left shape {(h, w)}")
        v_grid = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
        u_idx = np.clip(np.rint(u_right).astype(np.int32), 0, w - 1)
        sampled_r = disp_r[v_grid, u_idx]
        lr_err = np.abs(disp_l - sampled_r).astype(np.float32)
        valid &= np.isfinite(sampled_r) & (lr_err <= float(lr_max_diff_px))

    if max_disparity_grad_px is not None and float(max_disparity_grad_px) > 0.0:
        d_clean = np.where(finite_d, disp_l, 0.0)
        gx_l = np.abs(np.diff(d_clean, axis=1, prepend=d_clean[:, :1]))
        gx_r = np.abs(np.diff(d_clean, axis=1, append=d_clean[:, -1:]))
        gy_u = np.abs(np.diff(d_clean, axis=0, prepend=d_clean[:1, :]))
        gy_d = np.abs(np.diff(d_clean, axis=0, append=d_clean[-1:, :]))
        grad_max = np.maximum(np.maximum(gx_l, gx_r), np.maximum(gy_u, gy_d))
        valid &= grad_max <= float(max_disparity_grad_px)

    depth_out = np.where(valid, raw_depth, 0.0).astype(np.float32)
    return depth_out, np.ascontiguousarray(valid, dtype=np.bool_), lr_err


class FastFoundationStereoEstimator:
    """Real-time ONNX Runtime stereo depth estimator backed by ``nvidia/C-Fast-FoundationStereo``.

    Supports RGB stereo pairs (ZED / simulation) and monochrome/IR stereo pairs
    (e.g. Intel RealSense D4XX left/right IR streams). Outputs metric ``depth_m`` paired
    with a fail-closed ``valid_mask`` suitable for ``CalibratedRGBDFrame``.
    """

    def __init__(
        self,
        *,
        onnx_path: str | Path | None = None,
        repo_id: str = DEFAULT_STEREO_REPO_ID,
        onnx_filename: str = DEFAULT_STEREO_ONNX_FILENAME,
        local_files_only: bool = False,
        providers: Sequence[str] | None = None,
        check_lr_consistency: bool = True,
        lr_max_diff_px: float = 1.5,
        remove_invisible: bool = True,
        max_disparity_grad_px: float | None = 3.0,
        min_depth_m: float = 0.05,
        max_depth_m: float = 4.0,
        _session: Any | None = None,
    ) -> None:
        self.repo_id = str(repo_id)
        self.onnx_filename = str(onnx_filename)
        self.local_files_only = bool(local_files_only)
        self.check_lr_consistency = bool(check_lr_consistency)
        self.lr_max_diff_px = float(lr_max_diff_px)
        self.remove_invisible = bool(remove_invisible)
        self.max_disparity_grad_px = max_disparity_grad_px
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self._onnx_path = Path(onnx_path) if onnx_path is not None else None
        self._providers = tuple(providers) if providers is not None else ("CUDAExecutionProvider", "CPUExecutionProvider")
        self._session = _session
        self._active_provider = "mock" if _session is not None else "unloaded"

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "FastFoundationStereoEstimator requires onnxruntime / onnxruntime-gpu. "
                "Install optional extra `evidencescene[stereo]`."
            ) from exc

        ort.set_default_logger_severity(3)
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        if self._onnx_path is None:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ImportError("huggingface_hub is required to download C-Fast-FoundationStereo ONNX.") from exc
            resolved = hf_hub_download(
                self.repo_id,
                self.onnx_filename,
                local_files_only=self.local_files_only,
            )
            self._onnx_path = Path(resolved)

        so = ort.SessionOptions()
        so.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(self._onnx_path),
            sess_options=so,
            providers=list(self._providers),
        )
        active = self._session.get_providers()
        self._active_provider = str(active[0]) if active else "unknown"
        return self._session

    @property
    def active_provider(self) -> str:
        return self._active_provider

    def estimate_depth(
        self,
        left_image: np.ndarray,
        right_image: np.ndarray,
        *,
        fx_px: float,
        baseline_m: float,
        check_lr_consistency: bool | None = None,
        lr_max_diff_px: float | None = None,
        remove_invisible: bool | None = None,
        max_disparity_grad_px: float | None = ...,  # type: ignore[assignment]
        min_depth_m: float | None = None,
        max_depth_m: float | None = None,
    ) -> StereoDepthResult:
        """Run stereo inference and return metric depth + fail-closed `valid_mask`."""
        sess = self._ensure_session()
        use_lr = self.check_lr_consistency if check_lr_consistency is None else bool(check_lr_consistency)
        l_nchw, r_nchw, (orig_h, orig_w) = prepare_stereo_pair_imagenet(left_image, right_image, pad_multiple=32)

        t0 = time.perf_counter()
        if use_lr:
            # Batched B=2: [(L, R), (flip(R), flip(L))] for exact geometric L-R occlusion check
            l_batch = np.ascontiguousarray(np.concatenate([l_nchw, r_nchw[:, :, :, ::-1]], axis=0))
            r_batch = np.ascontiguousarray(np.concatenate([r_nchw, l_nchw[:, :, :, ::-1]], axis=0))
            out = sess.run(None, {"left_image": l_batch, "right_image": r_batch})[0]
            disp_l = np.ascontiguousarray(out[0, 0, :orig_h, :orig_w], dtype=np.float32)
            # Flip back the padded right disparity before unpadding the original width!
            disp_r_full = out[1, 0, :, ::-1]
            disp_r = np.ascontiguousarray(disp_r_full[:orig_h, :orig_w], dtype=np.float32)
        else:
            out = sess.run(None, {"left_image": l_nchw, "right_image": r_nchw})[0]
            disp_l = np.ascontiguousarray(out[0, 0, :orig_h, :orig_w], dtype=np.float32)
            disp_r = None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        eff_grad = self.max_disparity_grad_px if max_disparity_grad_px is ... else max_disparity_grad_px
        depth_m, valid_mask, lr_err = disparity_to_depth_and_valid_mask(
            disp_l,
            fx_px=float(fx_px),
            baseline_m=float(baseline_m),
            disparity_right_px=disp_r,
            min_depth_m=self.min_depth_m if min_depth_m is None else float(min_depth_m),
            max_depth_m=self.max_depth_m if max_depth_m is None else float(max_depth_m),
            remove_invisible=self.remove_invisible if remove_invisible is None else bool(remove_invisible),
            lr_max_diff_px=self.lr_max_diff_px if lr_max_diff_px is None else float(lr_max_diff_px),
            max_disparity_grad_px=eff_grad,
        )
        valid_fraction = float(np.mean(valid_mask)) if valid_mask.size > 0 else 0.0
        return StereoDepthResult(
            disparity_px=disp_l,
            depth_m=depth_m,
            valid_mask=valid_mask,
            lr_error_px=lr_err,
            valid_fraction=valid_fraction,
            latency_ms=round(latency_ms, 3),
            provider=self._active_provider,
            model_id=f"{self.repo_id}/{self.onnx_filename}",
        )

    def to_calibrated_frame(
        self,
        left_image: np.ndarray,
        right_image: np.ndarray,
        *,
        camera_id: str,
        intrinsics_3x3: np.ndarray,
        baseline_m: float,
        world_from_camera_4x4: np.ndarray,
        observation_ns: int,
        rgb_for_frame: np.ndarray | None = None,
        mount: str = "head",
        check_lr_consistency: bool | None = None,
    ) -> tuple[CalibratedRGBDFrame, StereoDepthResult]:
        """Estimate fail-closed stereo depth and return `(CalibratedRGBDFrame, StereoDepthResult)`."""
        K = np.asarray(intrinsics_3x3, dtype=np.float64).reshape(3, 3)
        fx_px = float(K[0, 0])
        res = self.estimate_depth(
            left_image,
            right_image,
            fx_px=fx_px,
            baseline_m=float(baseline_m),
            check_lr_consistency=check_lr_consistency,
        )
        rgb_src = left_image if rgb_for_frame is None else rgb_for_frame
        rgb_u8 = np.clip(_coerce_rgb_u8(rgb_src), 0.0, 255.0).astype(np.uint8)
        frame = CalibratedRGBDFrame(
            camera_id=str(camera_id),
            rgb_u8=rgb_u8,
            depth_m=res.depth_m,
            valid_mask=res.valid_mask,
            intrinsics_3x3=K,
            world_from_camera_4x4=np.asarray(world_from_camera_4x4, dtype=np.float64).reshape(4, 4),
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            mount=mount,
            observation_ns=int(observation_ns),
        )
        return frame, res
