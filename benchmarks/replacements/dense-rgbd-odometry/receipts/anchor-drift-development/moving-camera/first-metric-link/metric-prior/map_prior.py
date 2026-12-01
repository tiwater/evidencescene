"""Diagnostic single-view MapAnything replay using original calibration, with and without sparse depth."""

import argparse
import gzip
import hashlib
import json
import subprocess
from importlib.metadata import version
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from accelerate import cpu_offload, init_empty_weights
from mapanything.models import MapAnything
from mapanything.utils.image import preprocess_inputs
from safetensors import safe_open
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_alignment import observation_source
from measure_links import load_frame


class OffloadedMap(MapAnything):
    @property
    def device(self):
        return torch.device("cuda")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(model_dir, backbone):
    cfg = json.loads((model_dir / "config.json").read_bytes())
    cfg["encoder_config"]["torch_hub_pretrained"] = False
    hub_load = torch.hub.load

    def local(repo, name, *args, **kwargs):
        if "dinov2" not in str(repo):
            raise ValueError("unexpected torch hub dependency")
        kwargs.update(source="local", pretrained=False)
        return hub_load(str(backbone), name, *args, **kwargs)

    with init_empty_weights(), patch.object(torch.hub, "load", local):
        model = OffloadedMap(**cfg).eval()
    weights = load_file(str(model_dir / "model.safetensors"), device="cpu")
    with safe_open(model_dir / "model.safetensors", framework="pt") as checkpoint:
        for alias, stored in (checkpoint.metadata() or {}).items():
            if stored in weights and alias not in weights:
                weights[alias] = weights[stored]
    model.load_state_dict(weights, assign=True, strict=True)
    # The encoder wrapper calls forward_features/get_intermediate_layers directly.
    # Keep only the tokens and positional embedding accessed by those methods on
    # device. Transformer blocks still run through their individual forward hooks.
    backbone_module = model.encoder.model
    immediate = dict(backbone_module.named_parameters(recurse=False))
    cpu_offload(model, execution_device=torch.device("cuda"), state_dict=weights)
    for name, parameter in immediate.items():
        setattr(
            backbone_module,
            name,
            torch.nn.Parameter(parameter.detach().cuda(), requires_grad=False),
        )
    return model


def run(cache, work, model_dir, backbone):
    # Autocast must release each precision-converted block with its offload hook.
    torch.set_autocast_cache_enabled(False)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(
        2.6 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    model = load(model_dir, backbone)
    rows = json.loads(gzip.decompress((HERE.parent / "links.json.gz").read_bytes()))
    pictures = {(r["scene"], r["first"]): r["target"] for r in rows}
    out = []
    for (scene, i), name in sorted(pictures.items()):
        _, folder, k, target = observation_source(cache, scene, name)
        frame = load_frame(folder, i, target, k)
        h, w = frame.depth_mm.shape
        for provide_depth in (False, True):
            grids = []
            for flip in (False, True):
                rgb = frame.color_rgb[:, ::-1] if flip else frame.color_rgb
                depth = frame.depth_mm[:, ::-1] if flip else frame.depth_mm
                camera = k.copy()
                if flip:
                    camera[0, 2] = w - 1 - camera[0, 2]
                    camera[0, 1] *= -1
                view = dict(img=np.ascontiguousarray(rgb), intrinsics=camera)
                if provide_depth:
                    view.update(
                        depth_z=depth.astype(np.float32) * 0.001,
                        is_metric_scale=torch.tensor([True]),
                    )
                processed = preprocess_inputs(
                    [view], resize_mode="longest_side", size=350
                )
                with torch.inference_mode():
                    pred = model.infer(
                        processed,
                        memory_efficient_inference=True,
                        minibatch_size=1,
                        use_amp=True,
                        amp_dtype="bf16",
                        apply_mask=False,
                        mask_edges=False,
                    )[0]
                z = pred["depth_z"].detach().float().cpu().numpy().squeeze()
                del pred
                after = processed[0]["intrinsics"].float().cpu().numpy().squeeze()
                y, x = np.indices((h, w))
                rays = (
                    np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(camera).T
                )
                pix = rays @ after.T
                uv = (pix[:, :, :2] / pix[:, :, 2:]).astype(np.float32)
                mapped = cv2.remap(
                    z,
                    uv[:, :, 0],
                    uv[:, :, 1],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=np.nan,
                )
                grids.append(mapped[:, ::-1] if flip else mapped)
            file = (
                work / f"{scene}-{i:06d}-map-{'rgbd' if provide_depth else 'rgb'}.npz"
            )
            np.savez_compressed(file, direct=grids[0], reflected=grids[1])
            out.append(
                dict(
                    scene=scene,
                    frame=i,
                    provided_depth=provide_depth,
                    file=file.name,
                    sha256=sha(file),
                    image_sha256=sha(folder / f"{i:06d}.jpg"),
                    depth_sha256=sha(folder / f"{i:06d}.depth.png"),
                    calibration_sha256=sha(folder / "_camera_settings.json"),
                    intrinsics=k.tolist(),
                    network_grid=list(z.shape),
                )
            )
        print(f"verified predictions {scene} {i}", file=sys.stderr, flush=True)
    import mapanything

    code = Path(mapanything.__file__).resolve().parent
    backbone_files = sorted((backbone / "dinov2").rglob("*.py")) + [
        backbone / "hubconf.py"
    ]
    return dict(
        weights=sha(model_dir / "model.safetensors"),
        config=sha(model_dir / "config.json"),
        upstream_revision=subprocess.check_output(
            ["git", "-C", str(code), "rev-parse", "HEAD"], text=True
        ).strip(),
        backbone_python_manifest={
            str(f.relative_to(backbone)): sha(f) for f in backbone_files
        },
        uniception=version("uniception"),
        torch=str(torch.__version__),
        resize_longest_side=350,
        results=out,
        peak_bytes=int(torch.cuda.max_memory_allocated()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "work", "model_dir", "backbone"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    result = run(**vars(args))
    (args.work / "map.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
