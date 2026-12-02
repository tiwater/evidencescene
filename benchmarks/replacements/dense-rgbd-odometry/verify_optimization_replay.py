"""Verify complete archived pose lists and input identities in an optimization replay."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def verify(receipts, new):
    destinations = {}
    for group, count in (("reference", 9), ("generated", 9), ("laval", 3), ("dex", 3)):
        paths = sorted((receipts / "sdk-cuda-edges" / group).glob("*/score.json"))
        if len(paths) != count:
            raise ValueError(f"incomplete reference {group}")
        destinations.update({p.parent: new / group / p.parent.name for p in paths})
    destinations[receipts / "sdk-cuda-subject02-mug"] = new / "mug"
    model_root = receipts / "ycbm-default/cuda"
    for model in ["024_bowl", "036_wood_block", "003_cracker_box"]:
        destinations[model_root / model] = new / "ycbm" / model
    rows = []
    for base, trial in destinations.items():
        old, now = [json.loads((p / "score.json").read_bytes()) for p in (base, trial)]
        identities = {k: v for k, v in old.items() if k.endswith("_sha256")}
        if not identities or any(now.get(k) != v for k, v in identities.items()):
            raise ValueError(f"input identity mismatch {trial}")
        raw = [
            gzip.decompress((p / "poses.json.gz").read_bytes()) for p in (base, trial)
        ]
        a, b = map(json.loads, raw)
        if len(a) != len(b):
            raise ValueError(f"incomplete trajectory {trial}")
        changed = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        for key in ["auc", "denominator", "published", "over90"]:
            if not changed and old["candidate"][key] != now["candidate"][key]:
                raise ValueError(f"score mismatch {trial}")
        rows.append(
            dict(
                condition=trial.relative_to(new).as_posix(),
                identities=identities,
                frames=len(a),
                changed_frames=changed,
                byte_identical=raw[0] == raw[1],
                before_sha256=hashlib.sha256(raw[0]).hexdigest(),
                after_sha256=hashlib.sha256(raw[1]).hexdigest(),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = verify(args.receipts, args.new)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        len(rows),
        "conditions",
        sum(row["frames"] for row in rows),
        "frames",
        sum(len(row["changed_frames"]) for row in rows),
        "changed",
    )
    if any(not row["byte_identical"] for row in rows):
        raise SystemExit("trajectory differs from the archived control")
