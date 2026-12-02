"""Measure CPU precisions or CUDA FP32 for full-image detection plus a named query."""
import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evidencescene.explore_rgb import MODEL, REVISION, load_florence, detect_view


def run(action, frames, phrase, precision, device="cpu"):
    records = json.loads((action / "sam-owner/results.json").read_bytes())["records"]
    model, processor = load_florence()
    hardware = {"device": device}
    if device == "cuda":
        if precision != "float32":
            raise ValueError("The matched CUDA baseline uses float32")
        free, total = torch.cuda.mem_get_info()
        parameter_bytes = sum(t.numel() * t.element_size() for t in model.parameters())
        if free <= parameter_bytes:
            raise RuntimeError(f"CUDA has {free} bytes free for {parameter_bytes} bytes of weights")
        torch.cuda.reset_peak_memory_stats()
        model.to(device)
        torch.cuda.synchronize()
        hardware.update(gpu=torch.cuda.get_device_name(), device_total_bytes=total,
                        free_before_transfer_bytes=free, parameter_bytes=parameter_bytes)
    rows = []
    for frame in frames:
        content = (action / "sample" / f"{frame}.png").read_bytes()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        start = perf_counter()
        view = detect_view(model, processor, image, content, source_id=action.name, locate=phrase,
                           cpu_precision=precision)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        record = records[frame]
        mask_bytes = (action / "sam-owner" / record["mask_artifact"]).read_bytes()
        mask_digest = hashlib.sha256(mask_bytes).hexdigest()
        if record["index"] != frame or record["mask_sha256"] != mask_digest:
            raise ValueError(f"Unexpected reference for frame {frame}")
        with np.load(io.BytesIO(mask_bytes), allow_pickle=False) as data:
            mask = data["mask"].astype(bool)
        boxes = [c.bbox_xyxy for c in view.candidates if c.query_phrase == phrase]
        score = None
        if len(boxes) == 1:
            x, y, right, bottom = np.ceil(boxes[0]).astype(int)
            overlap = mask[y:bottom, x:right].sum()
            score = float(overlap / (mask.sum() + (right-x)*(bottom-y) - overlap))
        rows.append(dict(frame=frame, seconds=elapsed, rgb_sha256=view.observation_id,
                         mask_sha256=mask_digest, phrase_box_mask_iou=score,
                         candidates=[asdict(c) for c in view.candidates]))
    if device == "cuda":
        hardware.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return dict(**hardware, action=action.name, phrase=phrase, compute_precision=precision, model=MODEL, revision=REVISION,
                torch_version=str(torch.__version__), threads=torch.get_num_threads(),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), required=True)
    parser.add_argument("--phrase", required=True)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    args = parser.parse_args()
    result = run(args.action, args.frames, args.phrase, args.precision, args.device)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
