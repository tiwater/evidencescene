#!/usr/bin/env bash
# Reuse native's stored trajectories and stream the candidate on all 28 conditions.
set -euo pipefail
receipt=$(cd "$(dirname "$0")" && pwd)
parent=$(dirname "$receipt")
sdk=/home/hugh/tc/evidencescene-reachable-sources
frozen=74e877a89acd4a8c0f0786b291bf281ee347a36c
cache=${EVIDENCESCENE_DEV_CACHE:-$HOME/.cache/evidencescene-colab}
work="$cache/reachable-supplementary"
mkdir -p "$work"
exec 9>"$work/supplementary.lock"
flock 9
bash "$cache/continuous-camera-surface-guarded/guard-development-gpu.sh" "$work/replay-log" bash "$parent/sdk-fe78c52-28/run.sh" "$sdk" "$work/results" "$frozen"
python3 - "$work/results" "$receipt" "$parent/sdk-42bc199-28" <<'PY'
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

source, dest, previous = map(Path, sys.argv[1:])
read_audit = lambda folder: json.loads((folder / "independent-audit.json").read_bytes())
before, after = read_audit(previous), read_audit(source)
if before.keys() != after.keys() or len(after) != 28:
    raise ValueError("different recording roster")
rows = []
for key, score in after.items():
    if score["bundletrack"] != before[key]["bundletrack"]:
        raise ValueError(f"native score changed on {key}")
    folder = dest / key
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("poses.json.gz", "score.json"):
        shutil.copyfile(source / key / name, folder / name)
    poses = [json.loads(gzip.decompress((root / key / "poses.json.gz").read_bytes())) for root in (previous, dest)]
    identities = []
    for root in (previous, dest):
        metadata = json.loads((root / key / "score.json").read_bytes())
        identities.append({k: v for k, v in metadata.items() if k.endswith("_sha256")})
    if identities[0] != identities[1] or "baseline_sha256" not in identities[0]:
        raise ValueError(f"input or reference changed on {key}")
    changed = sum(a != b for a, b in zip(*poses, strict=True))
    rows.append(dict(stream=key, frames=len(poses[1]), changed=changed, file_identities=identities[1],
                     trajectory_sha256=hashlib.sha256((folder / "poses.json.gz").read_bytes()).hexdigest(),
                     candidate=score["candidate"], parent=before[key]["candidate"], native=score["bundletrack"]))
(dest / "verified.json").write_text(json.dumps(dict(parent="42bc199", trial="74e877a", rows=rows), indent=2) + "\n")
shutil.copyfile(source / "independent-audit.json", dest / "independent-audit.json")
PY
