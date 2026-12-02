"""Predict depth on original first-view color images with two fixed pretrained models."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, DepthProForDepthEstimation

from evidencescene.tracking._metric_bootstrap import MetricBootstrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_alignment import observation_source


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
        return SimpleNamespace(
            last_hidden_state=torch.cat(last),
            hidden_states={i: torch.cat(items) for i, items in hidden.items()},
        )


def run(cache, output, model_dir, method):
    rows = json.loads(gzip.decompress((HERE.parent / "links.json.gz").read_bytes()))
    files = {
        p.name: sha(p)
        for p in model_dir.iterdir()
        if p.name in ("model.safetensors", "config.json", "preprocessor_config.json")
    }
    # Each row starts at the first visible frame for that target.
    pictures = {(r["scene"], r["first"]): r["target"] for r in rows}
    output.mkdir(parents=True, exist_ok=True)
    limit = 3.25 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(limit)
    if method == "depthpro":
        model = DepthProForDepthEstimation.from_pretrained(
            model_dir, use_fov_model=False, dtype=torch.float16, local_files_only=True
        ).eval()
        patch = model.depth_pro.encoder.patch_encoder
        patch.model = PatchBatches(patch.model, patch.intermediate_hook_ids)
        processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    else:
        model = MetricBootstrap(model_dir)
    report = []
    for (scene, idx), name in sorted(pictures.items()):
        _, folder, k, _ = observation_source(cache, scene, name)
        image = folder / f"{idx:06d}.jpg"
        with Image.open(image) as picture:
            rgb = np.array(picture.convert("RGB"))
        grids = []
        for pixels in (rgb, np.ascontiguousarray(rgb[:, ::-1])):
            if method == "depthpro":
                inputs = processor(images=pixels, return_tensors="pt").pixel_values.to(
                    "cuda", torch.float16
                )
                with torch.inference_mode():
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
                    fov = np.rad2deg(2 * np.arctan(rgb.shape[1] / (2 * float(k[0, 0]))))
                    prediction.field_of_view = torch.tensor(
                        [fov], device="cuda", dtype=torch.float32
                    )
                    prediction.predicted_depth = prediction.predicted_depth.float()
                    grid = (
                        processor.post_process_depth_estimation(
                            prediction, target_sizes=[rgb.shape[:2]]
                        )[0]["predicted_depth"]
                        .cpu()
                        .numpy()
                    )
            else:
                grid = model.infer(pixels)
            if grid.shape != rgb.shape[:2] or not np.isfinite(grid).all():
                raise ValueError("invalid predicted depth grid")
            grids.append(grid)
        file = output / f"{scene}-{idx:06d}-{method}.npz"
        np.savez_compressed(file, direct=grids[0], reflected=grids[1][:, ::-1])
        report.append(
            dict(
                scene=scene,
                frame=idx,
                image_sha256=sha(image),
                file=file.name,
                sha256=sha(file),
                fx=float(k[0, 0]),
            )
        )
    return dict(
        method=method,
        model=files,
        torch=torch.__version__,
        images=report,
        peak_torch_allocated=int(torch.cuda.max_memory_allocated()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "output", "model_dir"):
        p.add_argument(arg, type=Path)
    p.add_argument("method", choices=("depthpro", "depthanything"))
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
