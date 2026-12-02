"""Collect the actual SDK handoff witness while driving an opened moving-camera stream."""

import gzip
import json
from pathlib import Path
import sys

import evidencescene.tracking as tracking
from combined_gap_worker import run


if __name__ == "__main__":
    repo, alternate, packet = map(Path, sys.argv[1:4])
    target, output, scene = sys.argv[4:]
    output = Path(output)
    observed = []

    class RecordHandoff(tracking.MeasuredGapRecoveryBackend):
        def track_registered(self, frame):
            row = super().track_registered(frame)
            if proof := row.get("initialization_handoff"):
                if not observed:
                    observed.append(proof)
                elif observed[0] != proof:
                    raise ValueError("published gauge transform changed")
            return row

    tracking.MeasuredGapRecoveryBackend = RecordHandoff
    run(repo, alternate, packet, target, output, "moving", scene)
    raw = json.loads(gzip.decompress(output.read_bytes()))
    raw["composed_sdk"]["handoff"] = observed
    output.write_bytes(
        gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0)
    )
