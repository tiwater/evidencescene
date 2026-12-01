"""Record sensor-only intermediate motions from the live development SDK on a single replay."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from evidencescene.tracking import _scene_supported_reentry as recovery
from evidencescene.tracking._scene_motion_link import SceneMotionLink
from evidencescene.tracking._foreground_flow_gauge import verify_motion

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"first-metric-link"))
from trace_initial_map import trace


def collect(replay, inputs, out, scene, target):
    rows = []
    state = {}
    original_recover = recovery.SceneSupportedReentry.recover
    original_propose = recovery.MeasuredCameraView.propose
    original_background = SceneMotionLink.estimate_background
    original_check = recovery.corroborate

    def recover(self, frame, index, get_model):
        state["frame"] = index
        try:
            return original_recover(self, frame, index, get_model)
        finally:
            state.clear()

    def propose(self, frame, view, get_model):
        row = dict(frame=state["frame"], source=self.index, source_pose=self.pose.tolist(),
                   source_hash=self.frame.evidence_hash, target_hash=frame.evidence_hash)
        state["attempt"] = row
        try:
            result = original_propose(self, frame, view, get_model)
            row.update(measured_seeds=len(self.seeds), accepted=result is not None)
            rows.append(row)
            return result
        finally:
            state.pop("attempt", None)

    def background(self, frame):
        result = original_background(self, frame)
        if "attempt" in state and result is not None:
            state["attempt"]["current_from_source"] = np.linalg.inv(result[0]).tolist()
            state["attempt"]["background"] = result[3]
        return result

    def check(ranges, seeds, pixels, intrinsics, camera_motion, current_ranges):
        result = original_check(ranges, seeds, pixels, intrinsics, camera_motion, current_ranges)
        fold = np.floor_divide(seeds, 16).astype(int).sum(axis=1) % 2
        state["attempt"].update(object_folds=np.bincount(fold, minlength=2).tolist(),
            verified_reprojection=verify_motion(ranges, seeds, pixels, intrinsics, camera_motion))
        return result

    recovery.SceneSupportedReentry.recover = recover
    recovery.MeasuredCameraView.propose = propose
    SceneMotionLink.estimate_background = background
    recovery.corroborate = check
    trace(replay, inputs, out, scene, target)
    (out/"attempts.json.gz").write_bytes(gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("replay", "inputs", "out"):
        p.add_argument(key, type=Path)
    for key in ("scene", "target"):
        p.add_argument(key)
    collect(**vars(p.parse_args()))
