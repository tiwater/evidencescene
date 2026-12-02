"""Measure exposure correction and transfer of one batch of GPU surface residuals."""

import argparse
import json
from time import perf_counter_ns

import cupy as cp
import numpy as np


def cpu(errors, fit):
    for e in errors:
        usable = fit & (e[:, 5] > 0) & (np.abs(e[:, 4]) < 0.02) & (np.abs(e[:, 0]) < 5)
        if usable.sum() >= 12:
            e[:, 1:4] -= np.median(e[usable, 1:4], axis=0)
    return errors


def measure(candidate):
    rng = np.random.default_rng(241)
    if candidate == "cuda":
        from evidencescene.tracking._surface_exposure import (
            correct_exposure,
            exposure_kernel,
        )

        kernel = exposure_kernel()
    else:
        from evidencescene.tracking._bidirectional_surface import exposure_corrected
    results = []
    for count in (50, 300, 900):
        for batch in (1, 12):
            data = rng.standard_normal((batch, count, 7)).astype(np.float32)
            data[:, :, 4] *= 0.013
            device = cp.asarray(data)
            fit = rng.random(count) > 0.33
            selected = cp.asarray(fit)
            expected = cpu(data.copy(), fit)
            times = {"cpu": [], candidate: []}
            for rep in range(42):
                for method in ("cpu", candidate) if rep % 2 else (candidate, "cpu"):
                    ready = device.copy()
                    cp.cuda.get_current_stream().synchronize()
                    start = perf_counter_ns()
                    if method == "cpu":
                        out = cpu(ready.get(), fit)
                    elif method == "batched":
                        out = exposure_corrected(ready.get(), fit)
                    else:
                        out = correct_exposure(ready, selected, kernel).get()
                    end = perf_counter_ns()
                    np.testing.assert_array_equal(
                        expected.view(np.uint32), out.view(np.uint32)
                    )
                    if rep >= 2:
                        times[method].append((end - start) / 1e3)
            results.append({"samples": count, "batch": batch, "microseconds": times})
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", choices=("cuda", "batched"), default="cuda")
    print(json.dumps(measure(p.parse_args().candidate), indent=2))
