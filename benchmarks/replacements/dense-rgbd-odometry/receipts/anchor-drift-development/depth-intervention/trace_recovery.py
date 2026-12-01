"""Locate pose-producing lines in the frozen development worker and check replay parity."""

import argparse
import gzip
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np


def trace(checkout, packet, target, original, output):
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(checkout / "benchmarks/replacements/dense-rgbd-odometry"))
    from replay_dex_observations import run

    from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend

    function = MultiviewRgbdBackend.track_registered
    source, start = inspect.getsourcelines(function)
    records = []
    root = None

    def calls(frame, event, arg):
        if (
            event != "call"
            or frame.f_code is not function.__code__
            or frame.f_locals["self"] is not root
        ):
            return None
        index = frame.f_locals["self"]._index
        history = []
        previous_line = None
        previous_pose = None

        def lines(f, event, arg):
            nonlocal previous_line, previous_pose
            if event not in ("line", "return"):
                return lines
            pose = f.f_locals.get("pose")
            blob = None if pose is None else np.asarray(pose, dtype="<f8").tobytes()
            if blob != previous_pose:
                line = previous_line - start
                history.append(
                    {
                        "line": previous_line,
                        "statement": source[line].strip(),
                        "pose_sha256": hashlib.sha256(blob).hexdigest()
                        if blob is not None
                        else None,
                    }
                )
            previous_pose = blob
            previous_line = f.f_lineno
            if event == "return" and isinstance(arg, dict):
                temporal = arg.get("temporal_motion_evidence") or {}
                records.append(
                    {
                        "frame": index,
                        "transitions": history,
                        "reported_method": temporal.get("method"),
                    }
                )
            return lines

        return lines

    raw = output.with_suffix(".json.gz")

    def traced(self, frame):
        nonlocal root
        if root is None:
            root = self
        if self is not root:
            return function(self, frame)
        old = sys.gettrace()
        sys.settrace(calls)
        try:
            return function(self, frame)
        finally:
            sys.settrace(old)

    MultiviewRgbdBackend.track_registered = traced
    try:
        run(packet, "sdk-cuda", target, raw)
    finally:
        MultiviewRgbdBackend.track_registered = function
    baseline = json.loads(gzip.decompress(original.read_bytes()))
    result = json.loads(gzip.decompress(raw.read_bytes()))
    if (
        result["poses"] != baseline["poses"]
        or result["decoded_inputs_sha256"] != baseline["decoded_inputs_sha256"]
        or len(records) != baseline["frames"]
    ):
        raise ValueError(
            f"parity or trace incomplete: {len(records)} records, {baseline['frames']} frames, equal poses={result['poses'] == baseline['poses']}"
        )
    output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("target", type=int)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trace(**vars(args))
