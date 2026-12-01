"""Collect proposed and rejected development motions before opening annotation files."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking import _foreground_flow_gauge as target_flow
from evidencescene.tracking import _multiview_registration as registration
from trace_initial_map import trace


def collect(replay, inputs, out, scene, target):
    attempts = []
    active = None
    original_trial = MultiviewRgbdBackend._link_cycle_depth
    original_register = registration.register
    original_support = target_flow.verify_motion
    original_flow = target_flow.tracked_points

    def measure(self, frame):
        nonlocal active
        _, anchor, pose, index = self._cycle_depth_anchor
        active = dict(frame=self._index, source_frame=index, source_digest=anchor.digest,
                      target_digest=frame.evidence_hash, source_pose=pose.tolist(),
                      proposals=[], flows=[], folds=[])
        try:
            result = original_trial(self, frame)
            active["accepted"] = result is not None
            attempts.append(active)
            return result
        finally:
            active = None

    def dense(*args, **kwargs):
        pose = original_register(*args, **kwargs)
        if active is not None and pose is not None:
            active["proposals"].append(pose.tolist())
        return pose

    def flow(*args, **kwargs):
        result = original_flow(*args, **kwargs)
        if active is not None:
            valid = result[1]
            active["flows"].append(dict(seeds=len(valid), verified=int(np.sum(valid))))
        return result

    def fold(measured, crop, earlier, intrinsics, inverse):
        result = original_support(measured, crop, earlier, intrinsics, inverse)
        if active is not None:
            group = np.floor_divide(crop, 16).astype(int).sum(axis=1) % 2
            active["folds"].append(dict(sizes=[int((group == j).sum()) for j in (0, 1)],
                                        accepted=result is not None))
        return result

    MultiviewRgbdBackend._link_cycle_depth = measure
    registration.register = dense
    target_flow.tracked_points = flow
    target_flow.verify_motion = fold
    trace(replay, inputs, out, scene, target)
    (out / "attempts.json.gz").write_bytes(gzip.compress(json.dumps(attempts, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "inputs", "out"):
        parser.add_argument(name, type=Path)
    for name in ("scene", "target"):
        parser.add_argument(name)
    collect(**vars(parser.parse_args()))
