"""Interleave scalar and batched consensus on identical recorded samples and compare the winning support."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from evidencescene.tracking._flow_consensus import consensus
from evidencescene.tracking._multiview_registration import rigid, transform


def scalar(source, target, samples):
    best = np.zeros(len(source), bool)
    for ids in samples:
        candidate = rigid(source[ids], target[ids])
        supported = (
            np.linalg.norm(transform(source, candidate) - target, axis=1) < 0.006
        )
        if supported.sum() > best.sum():
            best = supported
    return best


def run(directory):
    rows = []
    for f in sorted(directory.glob("call-*.npz")):
        with np.load(f, allow_pickle=False) as obs:
            args = tuple(obs[k] for k in ("source", "target", "samples"))
        expected = scalar(*args)
        np.testing.assert_array_equal(expected, consensus(*args))
        timings = {"scalar": [], "cuda": []}
        for label in ("scalar", "cuda", "cuda", "scalar") * 3:
            start = time.perf_counter_ns()
            got = (scalar if label == "scalar" else consensus)(*args)
            timings[label].append((time.perf_counter_ns() - start) / 1e6)
            np.testing.assert_array_equal(got, expected)
        rows.append(
            dict(
                file=f.name,
                input_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                points=len(args[0]),
                winner_inliers=int(expected.sum()),
                ms=timings,
            )
        )
    if len(rows) != len(range(0, int((directory / "calls.txt").read_text()), 16)):
        raise ValueError("incomplete sampled calls")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
