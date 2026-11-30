set -eu
c=$HOME/.cache/evidencescene-colab
while test ! -s "$c/local-dex-partial-material/summary.json"; do
 systemctl --user is-active --quiet es31-local-dex-partial-material || exit 1
 sleep 8
done
source <(sed -n '2p' "$c/learned-anchors/trial.sh")
export EVIDENCESCENE_BOOTSTRAP_MODEL=$(ls -d "$HOME"/.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Metric-Indoor-Small-hf/snapshots/* | head -1)
export EVIDENCESCENE_GRASP_HAND_MODEL="$c/contact-landmarks/hand_landmarker.task"
export EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS="$HOME/.cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth"
scene=004_007_024_037_040_052
bench=benchmarks/replacements/dense-rgbd-odometry/ycbm_validation.py
for target in 040_large_marker 004_sugar_box; do
 for round in 1 2; do
  arms=(control candidate)
  if test "$round" = 2; then arms=(candidate control); fi
  for arm in "${arms[@]}"; do
   repo=/home/hugh/tc/evidencescene-partial-grasp-material
   if test "$arm" = candidate; then repo=/home/hugh/tc/evidencescene-cuda-background-matches; fi
   cd "$repo"
   PYTHONPATH="$repo:$c/contact-landmarks/overlay" "$c/dev-cuda-env/bin/python" "$bench" --development-group "$scene" run "$c/spatial-transfer/data/inputs" "$c/tail-profiles/paired/$round/$arm" --backend sdk-cuda --scene "$scene" --target "$target" --measure-resources
  done
 done
done
