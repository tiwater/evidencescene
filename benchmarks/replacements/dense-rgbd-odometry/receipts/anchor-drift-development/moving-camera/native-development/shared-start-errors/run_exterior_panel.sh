#!/usr/bin/env bash
set -euo pipefail
repo=/home/hugh/tc/evidencescene-certified-exterior-ranges
cd "$repo"
source "$HOME/.cache/evidencescene-colab/exact-motion-votes-dev/env.sh"
bench=/home/hugh/tc/evidencescene-v3.1/benchmarks/replacements/dense-rgbd-odometry
dev="$bench/receipts/anchor-drift-development"
p="$dev/moving-camera/native-development"
b="$p/shared-start-errors"
work="$c/certified-exterior-ranges"
parent="$b/reciprocal-guarded-grasped"
out="$b/certified-exterior-grasped"
py="$c/dev-cuda-env/bin/python"
revision=$(git rev-parse HEAD)
test "$revision" = 0857cdbc724a31cbe9d12c74525b05368bc8b684
export PYTHONPATH="$PYTHONPATH:$bench"
exec 9>"$work/grasped.lock"
flock 9
mkdir -p "$out"
if ! test -s "$work/grasped.json"; then
  # The 32-track transfer prepared the two frozen harness trees and verified these two streams.
  test -s "$b/certified-exterior-sdk/verified.json"
  cp -an "$work/trajectories/diagnostic/." "$work/trajectories/"
  roster="$work/grasped-roster.txt"
  "$py" - "$parent/grasped.json" > "$roster" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))["rows"]
streams=["{subject}/{recording}/{camera}/{target}.json.gz".format_map(row) for row in rows]
if len(set(streams))!=48 or len(streams)!=48:
    raise ValueError("wrong enrollment")
print("\n".join(streams))
PY
  args=()
  while read -r track; do args+=(--track "$track"); done < "$roster"
  while [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 4096 ]] || [[ $(awk '/MemAvailable/ {print $2}' /proc/meminfo) -lt 5767168 ]]; do sleep 8; done
  "$py" "$dev/depth-intervention/transfer_reentry.py" "$c" "$work" --revision "$revision" "${args[@]}"
  "$py" "$dev/depth-intervention/score_transfer.py" "$c" "$work" --revision "$revision" --grasped-only --archive "$work/grasped-trajectories.tar.gz" > "$work/grasped.pending"
  mv "$work/grasped.pending" "$work/grasped.json"
fi
cp "$work/grasped.json" "$work/grasped-trajectories.tar.gz" "$out"
"$py" "$p/compare_dex_revisions.py" "$work/grasped.json" "$work/grasped-trajectories.tar.gz" --grasped-only --parent-scores "$parent/grasped.json" --parent-trajectories "$parent/grasped-trajectories.tar.gz" > "$work/comparison.pending"
mv "$work/comparison.pending" "$out/challenger-comparison.json"
"$py" "$b/changed_dex_errors.py" "$c" "$out/challenger-comparison.json" "$parent/grasped.json" "$parent/grasped-trajectories.tar.gz" "$work/grasped.json" "$work/grasped-trajectories.tar.gz" > "$work/errors.pending"
mv "$work/errors.pending" "$out/challenger-errors.json"
"$py" "$b/grasped_gap_profile.py" "$c" "$out" | gzip -n > "$work/profile.pending"
mv "$work/profile.pending" "$out/gap-profile.json.gz"
