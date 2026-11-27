"""Verify SDK and algorithm trajectories, input identity, and reported scores."""

import gzip
import hashlib
import json
from pathlib import Path

from summarize_qualification import aggregate

root = Path(__file__).resolve().parent / "receipts"
results = {}
for sdk, prototype in (("sdk", "patches"), ("sdk-edges", "edges")):
    replays = []
    groups = {}
    for group, count in (("reference", 9), ("generated", 9), ("laval", 3), ("dex", 3)):
        groups[group] = aggregate(root, sdk, group)
        records = sorted((root / sdk / group).glob("*/score.json"))
        if len(records) != count:
            raise ValueError(f"{sdk}/{group} incomplete")
        for record in records:
            rel = record.relative_to(root / sdk)
            current = json.loads(record.read_text())
            original = json.loads((root / prototype / rel).read_text())
            for key, value in current.items():
                if key.endswith("sha256") and original[key] != value:
                    raise ValueError(f"hash disagreement for {key} in {record}")
            a = gzip.decompress(record.with_name("poses.json.gz").read_bytes())
            b = gzip.decompress(
                (root / prototype / rel).with_name("poses.json.gz").read_bytes()
            )
            if a != b:
                raise ValueError(f"pose disagreement in {record}")
            for arm in ("candidate", "bundletrack"):
                for key in ("auc", "published", "denominator", "over90"):
                    if current[arm][key] != original[arm][key]:
                        raise ValueError(f"score disagreement in {record}")
            replays.append(
                dict(
                    sequence=str(rel.parent),
                    pose_payload_sha256=hashlib.sha256(a).hexdigest(),
                )
            )
    results[sdk] = dict(groups=groups, identical_replays=replays)
(root / "sdk-parity.json").write_text(json.dumps(results, indent=2) + "\n")
