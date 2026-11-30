"""First-view depth completion with independent sensor scale checks."""
import hashlib
from pathlib import Path
import os

import numpy as np


def sparse_patch_scales(depth_mm, target, direct, reflected):
    """Test the metric scale against spatially separate patches of real background range."""
    import cv2

    usable = (depth_mm > 0) & ~target & np.isfinite(direct) & np.isfinite(reflected)
    usable &= (direct > .05) & (reflected > .05)
    y, x = np.nonzero(usable)
    if len(x) < 9:
        return None
    # Neighboring readings from the same patch get one vote, including a
    # connected patch that crosses an arbitrary image-grid boundary.
    nearby = cv2.dilate(usable.astype(np.uint8), np.ones((5,5),np.uint8))
    _, labels = cv2.connectedComponents(nearby)
    ids = labels[y,x]
    order = np.argsort(ids, kind="stable")
    clusters = np.split(order, np.flatnonzero(np.diff(ids[order]))+1)
    centers, votes = [], []
    for indices in clusters:
        if len(indices) < 3:
            continue
        u, v = x[indices], y[indices]
        observed = depth_mm[v,u]*.001
        ratios = np.log(observed[:,None]/np.column_stack((direct[v,u],reflected[v,u])))
        median = np.median(ratios,axis=0)
        if np.max(np.median(abs(ratios-median),axis=0)) > .08:
            continue
        centers.append([u.mean(),v.mean()])
        votes.append(median)
    if len(votes) < 3:
        return None
    votes, centers = np.asarray(votes), np.asarray(centers)
    central = np.median(votes,axis=0)
    agree = (abs(votes-central) < .12).all(axis=1)
    if agree.sum() < 3 or 2*agree.sum() <= len(votes):
        return None
    if np.linalg.eigvalsh(np.cov(centers[agree].T))[0] < 8**2:
        return None
    # A held-out agreeing patch must obtain the same scale when excluded
    # from the fit; dissenting patch votes are still present in each refit.
    error = max(np.max(abs(votes[i]-np.median(np.delete(votes,i,axis=0),axis=0)))
                for i in np.flatnonzero(agree))
    scales = np.exp(np.median(votes[agree],axis=0))
    if error > .12 or np.min(scales) < .25 or np.max(scales) > 4:
        return None
    return scales, dict(measured_range_patches=len(votes), consistent_range_patches=int(agree.sum()),
                        max_left_out_abs_log_error=float(error), direct_scale=float(scales[0]),
                        reflected_scale=float(scales[1]))


class MetricBootstrap:
    def __init__(self, model_directory=None):
        configured = model_directory if model_directory is not None else os.environ.get("EVIDENCESCENE_BOOTSTRAP_MODEL")
        self.directory = Path(configured).expanduser().resolve() if configured else None
        self.model = None
        self.artifact_sha256 = None

    def infer(self, rgb):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        if self.model is None:
            directory = self.directory
            if directory is None:
                raise ValueError("a local metric depth model directory is required")
            artifacts = {}
            for name in ("model.safetensors", "config.json", "preprocessor_config.json"):
                checksum = hashlib.sha256()
                with (directory / name).open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(block)
                artifacts[name] = checksum.hexdigest()
            self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
            self.model = AutoModelForDepthEstimation.from_pretrained(
                directory, local_files_only=True, use_safetensors=True).to("cuda").eval()
            self.artifact_sha256 = artifacts
        with torch.inference_mode():
            pixels = self.processor(images=np.array(rgb, copy=True, order="C"),return_tensors="pt").pixel_values.to("cuda")
            prediction = self.model(pixel_values=pixels).predicted_depth[:,None]
            image = torch.nn.functional.interpolate(prediction, size=rgb.shape[:2],
                                                   mode="bilinear", align_corners=False)
            return image[0,0].float().cpu().numpy()

    def from_metric_prior(self, frame, prediction):
        """Return an explicitly provisional surface when sensor scale is unobservable."""
        original = frame.depth_mm
        mask = frame.mask > 0
        reflected = self.infer(np.ascontiguousarray(frame.color_rgb[:, ::-1]))[:, ::-1]
        valid = mask & np.isfinite(prediction) & np.isfinite(reflected)
        valid &= (prediction > .08) & (prediction < 8) & (reflected > .08) & (reflected < 8)
        if valid.sum() < .9 * mask.sum():
            return original, None
        disagreement = np.abs(np.log(prediction[valid] / reflected[valid]))
        calibration = None
        if np.percentile(disagreement, 90) > .12:
            fitted = sparse_patch_scales(original, mask, prediction, reflected)
            if fitted is None:
                return original, None
            scales, calibration = fitted
            prediction = prediction * scales[0]
            reflected = reflected * scales[1]
            valid &= (prediction > .08) & (prediction < 8) & (reflected > .08) & (reflected < 8)
            if valid.sum() < .9 * mask.sum():
                return original, None
            disagreement = np.abs(np.log(prediction[valid] / reflected[valid]))
            if np.percentile(disagreement, 90) > .12:
                return original, None
        estimate = np.zeros(prediction.shape, dtype=np.float32)
        estimate[valid] = np.sqrt(prediction[valid] * reflected[valid])
        known = valid & (original > 0)
        if known.any():
            sensor_error = np.abs(np.log(estimate[known] / (original[known] * .001)))
            if np.median(sensor_error) > .12:
                return original, None
        fill = valid & (original == 0)
        if np.count_nonzero(fill) < 16:
            return original, None
        completed = original.copy()
        completed[fill] = np.rint(estimate[fill] * 1000).astype(original.dtype)
        return completed, dict(
            source=("pretrained_metric_depth_prior_checked_by_range_patches" if calibration
                    else "uncalibrated_pretrained_metric_depth_prior"),
            **({"range_calibration": calibration} if calibration else {}),
            model="Depth-Anything-V2-Metric-Indoor-Small-hf",
            model_artifact_sha256=self.artifact_sha256,
            flip_log_depth_difference_p90=float(np.percentile(disagreement, 90)),
            measured_foreground_pixels=int(np.count_nonzero(known)),
            missing_pixels_filled=int(np.count_nonzero(fill)),
            requires_measured_pose_link=True,
        )

    def complete(self, frame):
        original = frame.depth_mm
        mask = np.asarray(frame.mask>0)
        measured = original>0
        if mask.sum()<32 or (mask & measured).sum() >= .30*mask.sum():
            return original,None
        if self.directory is None:
            return original, None
        z=self.infer(frame.color_rgb)
        # Estimate scale from one set of spatial cells and check it on another.
        # Foreground measurements remain available for a separate local check.
        y,x=np.nonzero(measured & ~mask & np.isfinite(z) & (z>.05))
        if len(y)<80:
            return self.from_metric_prior(frame, z)
        observed=original[y,x]*.001
        ratio=observed/z[y,x]
        key=(y//32)*((mask.shape[1]+31)//32)+x//32
        order=np.argsort(key,kind="stable")
        cells, starts=np.unique(key[order],return_index=True)
        # Sample within occupied cells so a sparse sensor packet cannot vanish
        # merely because its surviving rays fall between a regular pixel grid.
        ends=np.r_[starts[1:],len(key)]
        vote=np.array([np.median(ratio[order[np.linspace(start,end-1,min(32,end-start),dtype=int)]])
                       for start,end in zip(starts,ends)])
        valid=(vote>.25)&(vote<4.)
        fit=valid & (cells%3!=0)
        check=valid & (cells%3==0)
        if fit.sum()<8 or check.sum()<4:
            return self.from_metric_prior(frame, z)
        scale=float(np.median(vote[fit]))
        deviation=float(np.median(np.abs(np.log(vote[check]/scale))))
        if deviation>.12:
            if not (measured & mask).any():
                from ._bearing_range_support import local_ranges
                reflected = self.infer(np.ascontiguousarray(frame.color_rgb[:, ::-1]))[:, ::-1]
                local = local_ranges(frame, z, reflected)
                if local is not None:
                    local[1]["model_artifact_sha256"] = self.artifact_sha256
                    return local
            return original,None
        predicted=z*scale
        observed_mask=mask & measured & np.isfinite(predicted) & (predicted>.05)
        local_scale=1.
        if observed_mask.sum()>=8:
            local=original[observed_mask]*.001/predicted[observed_mask]
            local_scale=float(np.median(local))
            if not .65<local_scale<1.5 or np.median(np.abs(np.log(local/local_scale)))>.08:
                return original,None
        estimate = predicted*local_scale
        fill = mask & ~measured & np.isfinite(estimate) & (estimate>.08) & (estimate<8)
        if fill.sum()<16:
            return original,None
        completed=original.copy()
        completed[fill]=np.rint(1000*estimate[fill]).astype(completed.dtype)
        evidence=dict(source="rgb_metric_depth_estimate_calibrated_to_sensor",
                      model="Depth-Anything-V2-Metric-Indoor-Small-hf",
                      model_artifact_sha256=self.artifact_sha256,
                      missing_pixels_filled=int(fill.sum()), measured_foreground_pixels=int(observed_mask.sum()),
                      scale=scale, local_scale=local_scale, held_out_scale_median_abs_log_error=deviation)
        return completed,evidence
