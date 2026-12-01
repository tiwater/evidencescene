#!/usr/bin/env bash
set -euo pipefail
cache=$HOME/.cache/evidencescene-colab
bench=/home/hugh/tc/evidencescene-v3.1/benchmarks/replacements/dense-rgbd-odometry
dev="$bench/receipts/anchor-drift-development"
trial=/home/hugh/tc/evidencescene-reachable-sources
base=/home/hugh/tc/evidencescene-primary-surface-corroboration
old="$cache/primary-surface-corroboration"
short="$cache/reachable-source-sdk"
work="$cache/reachable-complete-development"
out="$dev/reachable-development"
arch=/home/hugh/tc/ticos-edge/artifacts/public-benchmark-ycbm-20261029
cd "$trial"
source "$cache/exact-motion-votes-dev/env.sh"
export PYTHONPATH="$PYTHONPATH:$bench"
py="$cache/dev-cuda-env/bin/python"
rev=$(git rev-parse HEAD); prev=$(git -C "$base" rev-parse HEAD)
test "$rev" = "$(git rev-parse 74e877a)"
test "$prev" = "$(git rev-parse 42bc199)"
mkdir -p "$work"
exec 9>"$work/complete.lock"; flock 9
while ! test -s "$dev/reciprocal-fresh/reachable-sdk/verified.json"; do
  systemctl --user is-active --quiet es31-reachable-source-sdk || exit 1
  sleep 8
done
while ! test -s "$dev/reciprocal-fresh/reachable-sdk/037_scissors/scores.json"; do
  systemctl --user is-active --quiet es31-reachable-source-moving || exit 1
  sleep 8
done
wait_capacity() {
  while [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 4096 ]] || [[ $(awk '/MemAvailable/ {print $2}' /proc/meminfo) -lt 5767168 ]]; do sleep 10; done
}
if ! test -s "$out/dex.json"; then
  for mode in normal diagnostic; do
    if ! test -e "$work/$mode"; then ln -s "$short/evidencescene-reachable-sources/$mode" "$work/$mode"; fi
  done
  mkdir -p "$work/trajectories"
  cp -an "$short/actual/trial/opened/." "$work/trajectories/"
  wait_capacity
  "$py" "$dev/depth-intervention/transfer_reentry.py" "$cache" "$work" --revision "$rev"
  "$py" "$dev/depth-intervention/score_transfer.py" "$cache" "$work" --revision "$rev" --archive "$work/dex-trajectories.tar.gz" > "$work/dex.pending"
  cp "$work/dex-trajectories.tar.gz" "$out/dex-trajectories.tar.gz"
  mv "$work/dex.pending" "$out/dex.json"
fi
reuse="$dev/moving-camera/first-metric-link/reuse_control.py"
transfer="$dev/depth-intervention/transfer_moving_camera.py"
for scene_dir in "$old"/verified/ten/*; do
  name=$(basename "$scene_dir")
  if test -s "$work/$name/moving-camera/scores.json"; then continue; fi
  found=()
  for dataset in metric-transfer link-transfer spatial-transfer rotation-transfer prior-transfer; do
    if test -d "$cache/$dataset/data/inputs/$name"; then found+=("$dataset"); fi
  done
  test "${#found[@]}" -eq 1
  wait_capacity
  "$py" "$reuse" "$old/$name/moving-camera/$name" "$work/$name/moving-camera/$name"
  "$py" "$transfer" "$cache" "$work/$name" "$base" "$trial" "$arch" --revision "$rev" --control-revision "$prev" --dataset "${found[0]}" --scenes "$name"
done
groups=(003_007_009_010 004_024_025_052_061 005_006_008_009_011_024 009_010_019_035_040 006_011_021_035)
scenes=(003_007_009_010 004_024_025_052_061 005_006_008_009_011_024 009_010_019_035_040 006_011_021_035_clutter 006_011_021_035_mediumclutter 006_011_021_035_noclutter)
if ! test -s "$work/seven/moving-camera/scores.json"; then
  for g in "${groups[@]}"; do "$py" "$reuse" "$old/seven/moving-camera/$g" "$work/seven/moving-camera/$g"; done
  wait_capacity
  "$py" "$transfer" "$cache" "$work/seven" "$base" "$trial" "$arch" --revision "$rev" --control-revision "$prev" --dataset foreground-flow-seven --scenes "${scenes[@]}"
fi
collect="$dev/moving-camera/first-metric-link/collect_panel.py"
for set in ten seven; do
  extras=(); src=$work
  if [[ $set = seven ]]; then extras=(--extension); src=$work/seven; fi
  "$py" "$collect" "$src" "$out/$set" "/home/hugh/tc/evidencescene-v3.1" "$prev" "$rev" "${extras[@]}" > "$work/panel.pending"
  mv "$work/panel.pending" "$out/$set-panel.json"
done
"$py" "$dev/moving-camera/first-metric-link/join_panels.py" "$out/ten" "$out/seven" > "$work/panel.pending"
mv "$work/panel.pending" "$out/ycbm-17.json"
OPENBLAS_NUM_THREADS=1 "$py" "$dev/moving-camera/native-development/score.py" "$cache" "$arch/ycb_models_aligned_cm.tar.gz" --sdk-dir "$out/ten" --panel "$out/ten-panel.json" > "$work/panel.pending"
mv "$work/panel.pending" "$out/ycbm-native-ten.json"
