"""Probe one CPU tracker in a fresh process using the Laval replay environment."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import resource
from types import SimpleNamespace

import cv2
import torch

from point2pose.modules.tracker.tapir_tracker import TapirTracker
from run_laval_unified_2x2 import _cpu_memory_sample, _malloc_trim, _predict_tapir_chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("original", "reuse"))
    parser.add_argument("--trim", action="store_true",
                        help="Measure RSS before and after glibc malloc_trim at each frame boundary")
    args = parser.parse_args()
    samples = []
    if args.trim:
        trim = _malloc_trim()
        if trim is None:
            parser.error("--trim requires an allocator with malloc_trim")
        torch.set_grad_enabled(False)
    cache = Path(os.environ["EVIDENCESCENE_RUN_CACHE_ROOT"])
    directory = cache / "links/laval/clock-full/sample"

    def rgb(index):
        return cv2.cvtColor(cv2.imread(str(directory / f"{index}.png")), cv2.COLOR_BGR2RGB)

    tracker = TapirTracker(dict(device="cpu", checkpoint_path=str(cache / "bootstapir-cpu.pt"),
                                resize_height=480, resize_width=480))
    if args.mode == "reuse":
        model = tracker._model
        model.estimate_trajectories = partial(_predict_tapir_chunks, model.estimate_trajectories)
    anchor = SimpleNamespace(rgb=rgb(0), id=0)
    tracker.initialize(anchor)
    tracker.add_query_points(anchor, [(300 + j % 20, 310 + j // 20) for j in range(30)])
    digest = hashlib.sha256()
    for i in (1, 2, 3):
        if i == 2:
            tracker.add_query_points(anchor, [(330 + j % 20, 320 + j // 20) for j in range(355)])
        image = torch.from_numpy(cv2.resize(rgb(i), (480, 480)))[None, None]
        *predictions, tracker._causal_state = tracker._online_model_predict(
            tracker._model, image, tracker.query_features, tracker._causal_state)
        for tensor in predictions:
            digest.update(tensor.contiguous().numpy().data)
        for level in tracker._causal_state:
            for tensor in level.values():
                digest.update(tensor.contiguous().numpy().data)
        if args.trim:
            before = _cpu_memory_sample(tracker)
            trim(0)
            after = _cpu_memory_sample(tracker)
            samples.append(dict(frame=i, before=before, after=after))
    result = dict(mode=args.mode, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  digest=digest.hexdigest())
    if args.trim:
        result["trim_samples"] = samples
    print(json.dumps(result))


if __name__ == "__main__":
    main()
