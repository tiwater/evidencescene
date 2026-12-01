"""Reuse a source-verified development trajectory as the control in a subsequent accuracy replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def reuse(source, dest):
    rows = json.loads((source / "paired-score.json").read_bytes())
    for row in rows:
        relative = Path(row["scene"]) / (row["object"] + ".json.gz")
        old = source / "candidate" / relative
        new = dest / "control" / relative
        digest = row["candidate_sha256"]
        if hashlib.sha256(old.read_bytes()).hexdigest() != digest:
            raise ValueError("source receipt changed")
        new.parent.mkdir(parents=True, exist_ok=True)
        if not new.exists():
            os.link(old, new)
        elif hashlib.sha256(new.read_bytes()).hexdigest() != digest:
            raise ValueError("destination control differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    reuse(**vars(p.parse_args()))
