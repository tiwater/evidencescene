"""Alternate baseline and current depth kernels on identical captured frames."""

import argparse
import json
import sys
import subprocess
from pathlib import Path
from time import perf_counter_ns
import cv2
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", choices=("cpu", "cuda"))
parser.add_argument("output", type=Path)
parser.add_argument("--baseline", default="eda713f")
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root), str(root / "benchmarks/competitors/2026-11-21-public-suite")]
from suite_common import default_paths, open_laval_frames_and_gt
from evidencescene.tracking import _multiview_registration as reg

relative = (
    "evidencescene/tracking/_multiview_cuda.py"
    if args.device == "cuda"
    else "evidencescene/tracking/_multiview_registration.py"
)
scope = {
    "__name__": "evidencescene.tracking._baseline_depth",
    "__package__": "evidencescene.tracking",
}
exec(
    subprocess.check_output(
        ["git", "-C", str(root), "show", f"{args.baseline}:{relative}"]
    ),
    scope,
)
if args.device == "cuda":
    from evidencescene.tracking._multiview_cuda import CudaRegistration

    old, new = scope["CudaRegistration"](), CudaRegistration()
    new.pool = old.pool
    methods = [old.prepare_depth, new.prepare_depth]
else:
    methods = [scope["supported_depth"], reg.supported_depth]
cv2.setNumThreads(1)
paths = default_paths()
frames, _, _, _ = open_laval_frames_and_gt(paths["laval_root"] / "clock-hard")
samples = []
for index in (0, 20, 80, 130, 200):
    f = frames[index]
    samples.append((f["mask"], f["depth_mm"]))
results = {}
for label in ("laval", "ycb"):
    if label == "ycb":
        seq = paths["ycb_root"] / "bleach0"
        masks = sorted((seq / "gt_mask").glob("*.png"))
        samples = []
        for i in [0, 33, 180, 259, 400]:
            p = masks[i]
            m = cv2.imread(str(p), -1) > 0
            if m.ndim == 3:
                m = m.any(2)
            samples.append((m, cv2.imread(str(seq / "depth" / p.name), -1)))
    if args.device == "cpu":
        samples = [(m, z * 0.001) for m, z in samples]
    measurements = [[], []]
    for epoch in range(10):
        for j, (mask, z) in enumerate(samples):
            pair = {}
            for arm in (0, 1) if (j + epoch) % 2 == 0 else (1, 0):
                if args.device == "cuda":
                    old.full_depth = None
                    new.full_depth = None
                t = perf_counter_ns()
                pair[arm] = methods[arm](mask, z)
                ms = (perf_counter_ns() - t) / 1e6
                if epoch >= 2:
                    measurements[arm].append(ms)
            np.testing.assert_array_equal(pair[0][0], pair[1][0])
            np.testing.assert_allclose(pair[0][1], pair[1][1], rtol=0, atol=2e-14)
            del pair
    results[label] = dict(
        shape=list(samples[0][0].shape),
        samples=len(measurements[0]),
        baseline=np.percentile(measurements[0], [50, 95]).tolist(),
        crop=np.percentile(measurements[1], [50, 95]).tolist(),
    )
print(results)
args.output.write_text(
    json.dumps(
        dict(
            device=args.device,
            baseline=args.baseline,
            host=subprocess.check_output(["uname", "-m"], text=True).strip(),
            results=results,
        ),
        indent=2,
    )
    + "\n"
)
