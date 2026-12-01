"""Record bounded samples of the actual motion hypothesis inputs from a development replay."""

import argparse
import runpy
import sys
from pathlib import Path

import numpy as np

from evidencescene.tracking import _context_rgbd_flow as flow


def record(directory, replay, packet, target):
    original = flow.consensus
    calls = 0

    def capture(a, b, samples):
        nonlocal calls
        if calls % 16 == 0:
            np.savez_compressed(
                directory / f"call-{calls:04d}.npz", source=a, target=b, samples=samples
            )
        calls += 1
        return original(a, b, samples)

    flow.consensus = capture
    sys.argv = [
        str(replay),
        str(packet),
        "sdk-cuda",
        str(target),
        str(directory / "instrumented.json.gz"),
    ]
    sys.path.insert(0, str(replay.parent))
    runpy.run_path(str(replay), run_name="__main__")
    (directory / "calls.txt").write_text(str(calls) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("directory", "replay", "packet"):
        p.add_argument(arg, type=Path)
    p.add_argument("target", type=int)
    record(**vars(p.parse_args()))
