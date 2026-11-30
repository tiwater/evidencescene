"""Experimental first-view depth completion with independent sensor scale checks."""
from pathlib import Path
import os

import cv2
import numpy as np


class MetricBootstrap:
    def __init__(self):
        self.model = None

    def infer(self, rgb):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        if self.model is None:
            directory = Path(os.environ["EVIDENCESCENE_BOOTSTRAP_MODEL"])
            self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
            self.model = AutoModelForDepthEstimation.from_pretrained(directory, local_files_only=True).to("cuda").eval()
        with torch.inference_mode():
            pixels = self.processor(images=rgb,return_tensors="pt").pixel_values.to("cuda")
            prediction = self.model(pixel_values=pixels).predicted_depth[:,None]
            image = torch.nn.functional.interpolate(prediction, size=rgb.shape[:2],
                                                   mode="bilinear", align_corners=False)
            return image[0,0].float().cpu().numpy()

    def complete(self, frame):
        original = frame.depth_mm
        mask = np.asarray(frame.mask>0)
        measured = original>0
        if mask.sum()<32 or (mask & measured).sum() >= .30*mask.sum():
            return original,None
        z=self.infer(frame.color_rgb)
        # Estimate scale from one set of spatial cells and check it on another.
        # Foreground measurements remain available for a separate local check.
        y,x=np.nonzero(measured & ~mask & np.isfinite(z) & (z>.05))
        if len(y)<80:
            return original,None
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
            return original,None
        scale=float(np.median(vote[fit]))
        deviation=float(np.median(np.abs(np.log(vote[check]/scale))))
        if deviation>.12:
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
                      missing_pixels_filled=int(fill.sum()), measured_foreground_pixels=int(observed_mask.sum()),
                      scale=scale, local_scale=local_scale, held_out_scale_median_abs_log_error=deviation)
        return completed,evidence
