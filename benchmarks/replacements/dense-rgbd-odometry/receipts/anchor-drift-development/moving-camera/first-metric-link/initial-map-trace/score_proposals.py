"""Independently score unpublished relative transforms after a completed development replay."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure_links import movement_error, reference


def run(attempts, truth, first, name):
    rows = json.loads(gzip.decompress(attempts.read_bytes()))
    origin = reference(truth, first, name)
    result = []
    for row in rows:
        for relative in row["proposals"]:
            pose = np.asarray(relative) @ np.asarray(row["source_pose"])
            label = reference(truth, row["frame"], name)
            result.append(dict(frame=row["frame"], accepted=row["accepted"],
                               target_digest=row["target_digest"], flows=row["flows"], folds=row["folds"],
                               reference_sha256=hashlib.sha256((truth / f'{row["frame"]:06d}.json').read_bytes()).hexdigest(),
                               **movement_error(pose, origin, label)))
    return dict(attempts=len(rows), proposals=result,
                first_reference_sha256=hashlib.sha256((truth / f"{first:06d}.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempts", type=Path)
    p.add_argument("truth", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("name")
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
