"""Check instrumented development output against the original, including every returned pose."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def summarize(traced_file, original_file, events_file):
    with gzip.open(traced_file) as f, gzip.open(original_file) as g, gzip.open(events_file) as h:
        traced, original, events = map(json.load, (f, g, h))
    timings = {"update_ms", "stream_elapsed_s", "cold_start_to_first_output_s", "peak_rss_kib", "gpu_usage"}
    assert traced.keys() == original.keys()
    assert all(traced[k] == original[k] for k in traced.keys() - timings)
    assert len(traced["poses"]) == len(events)
    for i, (pose, row) in enumerate(zip(traced["poses"], events)):
        assert row["frame"] == i and row["pose"] == (pose is not None)
    return dict(stream_positions=len(events), poses_sha256=digest(traced["poses"]),
                implementation=traced["implementation"], inputs=traced["decoded_inputs_sha256"],
                source_pose_count=sum(row["pose"] for row in events),
                raw_archive_sha256=hashlib.sha256(original_file.read_bytes()).hexdigest(),
                traced_archive_sha256=hashlib.sha256(traced_file.read_bytes()).hexdigest(),
                trace_sha256=hashlib.sha256(events_file.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("traced_file", "original_file", "events_file"):
        p.add_argument(name, type=Path)
    print(json.dumps(summarize(**vars(p.parse_args())), indent=2, allow_nan=False))
