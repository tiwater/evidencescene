"""Reference an uncertain first-view range to a subsequent independently measured surface."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, DepthProForDepthEstimation

from ._metric_bootstrap import MetricBootstrap

ARTIFACTS = {
    "config.json": "995993be477aefdf41468ca51e171afd26b59aeee4b0afc4ef16957f0b622222",
    "preprocessor_config.json": "88c3e95c10d3780840674bfd52581de03c547cf0a4976b9c4779dd8e2fc5af05",
    "model.safetensors": "9c6811e3165485b9a94a204329860cb333a79877e757eb795a179a4ea34bbcf7",
}


class PatchBatches(torch.nn.Module):
    def __init__(self, encoder, hooks):
        super().__init__()
        self.encoder = encoder
        self.hooks = [i + 1 for i in hooks]

    def forward(self, pixels, **kwargs):
        last = []
        hidden = {i: [] for i in self.hooks}
        for part in pixels.split(2):
            item = self.encoder(part, **kwargs)
            last.append(item.last_hidden_state)
            for i in self.hooks:
                hidden[i].append(item.hidden_states[i])
        return SimpleNamespace(last_hidden_state=torch.cat(last),
                               hidden_states={i: torch.cat(items) for i, items in hidden.items()})


class IndependentMetricPrior(MetricBootstrap):
    def __init__(self, directory):
        super().__init__(directory)
        self.surface = None
        self.attempted = False

    @torch.inference_mode()
    def infer(self, pixels):
        model = self.model
        inputs = self.processor(images=pixels, return_tensors="pt").pixel_values.to("cuda", torch.float16)
        # These are the original inference stages. Only one stage's weights
        # reside on the GPU at a time on the shared development device.
        model.depth_pro.cuda()
        features = model.depth_pro(inputs, return_dict=True).features
        model.depth_pro.cpu()
        torch.cuda.empty_cache()
        model.fusion_stage.cuda()
        final = model.fusion_stage(features)[-1]
        del features
        model.fusion_stage.cpu()
        torch.cuda.empty_cache()
        model.head.cuda()
        prediction = SimpleNamespace(predicted_depth=model.head(final))
        del final
        model.head.cpu()
        torch.cuda.empty_cache()
        # Use the horizontal FOV of the registered camera at its native pixel size.
        fov = np.rad2deg(2*np.arctan(pixels.shape[1]/(2*float(self.k[0,0]))))
        prediction.field_of_view = torch.tensor([fov],device="cuda",dtype=torch.float32)
        prediction.predicted_depth = prediction.predicted_depth.float()
        grid = self.processor.post_process_depth_estimation(prediction, target_sizes=[pixels.shape[:2]])[0]["predicted_depth"].cpu().numpy()
        return grid

    def bootstrap(self, frame):
        mask = frame.mask > 0
        if self.attempted or mask.sum() < 32 or np.count_nonzero(mask & (frame.depth_mm > 0)) >= .30 * mask.sum():
            return None
        self.attempted = True
        for filename, expected in ARTIFACTS.items():
            with (self.directory / filename).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("unexpected auxiliary depth model artifact")
        self.k = frame.intrinsics.copy()
        self.model = DepthProForDepthEstimation.from_pretrained(
            self.directory, use_fov_model=False, dtype=torch.float16, local_files_only=True
        ).eval()
        patch = self.model.depth_pro.encoder.patch_encoder
        patch.model = PatchBatches(patch.model, patch.intermediate_hook_ids)
        self.processor = AutoImageProcessor.from_pretrained(self.directory, local_files_only=True)
        self.artifact_sha256 = dict(ARTIFACTS)
        try:
            grid, evidence = self.complete(frame)
        finally:
            self.model = self.processor = None
        if evidence is None:
            return None
        x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
        region = np.s_[y:y+h, x:x+w]
        self.surface = np.where(mask[region],grid[region],0), (x,y)
        return grid, dict(evidence, model="apple/DepthPro-hf", model_artifact_sha256=dict(ARTIFACTS),
                          source="provisional_focal_calibrated_depth_prior", source_hash=frame.evidence_hash,
                          original_calibration=evidence["source"], requires_measured_pose_link=True)

    def verify(self, frame, link):
        if self.surface is None:
            return link
        grid, (x0,y0) = self.surface
        valid = cv2.erode(np.uint8(frame.mask), np.ones((3,3),np.uint8)) > 0
        y,x = np.nonzero(valid & (frame.depth_mm > 0))
        if len(x) < 12:
            return None
        cells = (y//4) * ((frame.mask.shape[1]+3)//4) + x//4
        _, sel = np.unique(cells,return_index=True)
        x,y = x[sel],y[sel]
        z = frame.depth_mm[y,x] * .001
        k = frame.intrinsics
        rays = np.column_stack((x,y,np.ones(len(x)))) @ np.linalg.inv(k).T
        back = np.linalg.inv(link[0])
        points = (rays*z[:,None]) @ back[:3,:3].T + back[:3,3]
        uv = points @ k.T
        px,py = np.rint(uv[:,:2]/np.maximum(uv[:,2:],1e-6)).astype(int).T
        px,py = px-x0,py-y0
        use = (points[:,2] > .08) & (px>=0) & (py>=0) & (px<grid.shape[1]) & (py<grid.shape[0])
        predicted = grid[py[use],px[use]]*.001
        depth = points[use,2]
        valid = predicted > .08
        if valid.sum() < 12:
            return None
        error = abs(np.log(depth[valid]/predicted[valid]))
        if np.median(error) > .12 or np.mean(error<.20)<.75:
            return None
        return link[0], dict(link[1], prior_range_cells=int(valid.sum()),
                             prior_median_absolute_log_error=float(np.median(error)))
