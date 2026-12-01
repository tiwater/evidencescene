"""Run one pinned native output mode on a previously opened natural recording."""

import sys
from pathlib import Path

import ycbm_validation


if __name__ == "__main__":
    inputs, output, scene, target, mode = sys.argv[1:]
    groups = ycbm_validation.SPLIT["partitions"]
    if (
        scene not in groups["opened"] + groups["validation"]
        or scene in groups["reserved_test"]
    ):
        raise ValueError("scene outside opened transfer panel")
    if mode not in ("bundletrack", "bundletrack-online"):
        raise ValueError("unexpected native mode")
    ycbm_validation.SCENES = [scene]
    ycbm_validation.run(
        Path(inputs), Path(output), mode, scene, target, measure_resources=True
    )
