set -eu
c=$HOME/.cache/evidencescene-colab
d=$c/supplementary-e88bf9c
repo=/home/hugh/tc/evidencescene-gpu-pair-search
bench=benchmarks/replacements/dense-rgbd-odometry
report=/home/hugh/tc/evidencescene-v3.1/$bench/receipts/anchor-drift-development
while test ! -s "$report/dex-development/pairs-e88bf9c-open-aggregate.json"; do
 systemctl --user is-active --quiet es31-gpu-pair-search-all-open || exit 1
 sleep 15
done
cd "$repo"
test "$(git rev-parse HEAD)" = "e88bf9c3c53f05f0616bd989955d21f869aa37ea"
source <(sed -n '2p' "$c/learned-anchors/trial.sh")
source <(sed -n '5,7p' "$c/local-dex-surface-3d89994-fifth/run.sh")
export PYTHONPATH="$repo:$c/contact-landmarks/overlay" TICOS_EDGE_ROOT=/home/hugh/tc/ticos-edge
p=$c/dev-cuda-env/bin/python
out=$d/suite
for scene in clock-hard clock-full cookiejar; do
 test -s "$out/$scene/score.json" || "$p" "$bench/qualify_laval.py" "$scene" "$out/$scene" --sdk --edges --device cuda
done
for seq in bleach0 bleach_hard_00_03_chaitanya cracker_box_reorient cracker_box_yalehand0 mustard0 mustard_easy_00_02 sugar_box1 sugar_box_yalehand0 tomato_soup_can_yalehand0; do
 for mask in reference generated; do
  dst="$out/ycb/$seq/$mask"
  test -s "$dst/score.json" || "$p" "$bench/qualify.py" "$seq" "$mask" "$dst" --sdk --edges --device cuda
 done
done
papers=$TICOS_EDGE_ROOT/docs/papers
models=$c/development-score-models
"$p" "$bench/qualify_dex.py" "$papers/dexycb-multiobject-development-20261029" "$models" "$out/dex" --edges --device cuda
"$p" "$bench/qualify_dex_mug.py" "$papers/dexycb-subject02-development-20261029" "$out/mug" --device cuda
"$p" "$bench/qualify_ycbm.py" "$papers/ycbm-moving-camera-development-20261029" "$out/ycbm" --device cuda
"$p" "/home/hugh/tc/evidencescene-v3.1/$bench/audit_development_poses.py" "$out" "$TICOS_EDGE_ROOT" "$models" "$out/independent-audit.json"
python3 "$d/archive.py"
