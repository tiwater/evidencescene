#!/usr/bin/env bash
# Reuse the archived native trajectories and score the frozen SDK independently.
set -euo pipefail
candidate=${1:?supply the checkout containing the frozen candidate}
dest=${2:?supply the output directory}
research=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
expected=${3:-fe78c52958210f8166fc398206be17f5f2c7f3d7}
test "$(git -C "$candidate" rev-parse HEAD)" = "$expected"
git -C "$candidate" diff --quiet HEAD -- evidencescene benchmarks
cache=${EVIDENCESCENE_DEV_CACHE:-$HOME/.cache/evidencescene-colab}
export TICOS_EDGE_ROOT=${TICOS_EDGE_ROOT:-/home/hugh/tc/ticos-edge}
cd "$candidate"
source "$cache/exact-motion-votes-dev/env.sh"
py="$cache/dev-cuda-env/bin/python"
bench=benchmarks/replacements/dense-rgbd-odometry
mkdir -p "$dest"
for scene in clock-hard clock-full cookiejar; do
    if [[ ! -s "$dest/$scene/score.json" ]]; then
        "$py" "$bench/qualify_laval.py" "$scene" "$dest/$scene" --sdk --edges --device cuda
    fi
done
for seq in bleach0 bleach_hard_00_03_chaitanya cracker_box_reorient cracker_box_yalehand0 mustard0 mustard_easy_00_02 sugar_box1 sugar_box_yalehand0 tomato_soup_can_yalehand0; do
    for mask in reference generated; do
        out="$dest/ycb/$seq/$mask"
        if [[ ! -s "$out/score.json" ]]; then
            "$py" "$bench/qualify.py" "$seq" "$mask" "$out" --sdk --edges --device cuda
        fi
    done
done
papers="$TICOS_EDGE_ROOT/docs/papers"
models="$cache/development-score-models"
"$py" "$bench/qualify_dex.py" "$papers/dexycb-multiobject-development-20261029" "$models" "$dest/dex" --edges --device cuda
"$py" "$bench/qualify_dex_mug.py" "$papers/dexycb-subject02-development-20261029" "$dest/mug" --device cuda
"$py" "$bench/qualify_ycbm.py" "$papers/ycbm-moving-camera-development-20261029" "$dest/ycbm" --device cuda
"$py" "$research/$bench/audit_development_poses.py" "$dest" "$TICOS_EDGE_ROOT" "$models" "$dest/independent-audit.json"
