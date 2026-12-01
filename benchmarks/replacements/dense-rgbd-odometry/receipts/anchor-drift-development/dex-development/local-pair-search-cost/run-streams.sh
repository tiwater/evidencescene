set -eu
c=$HOME/.cache/evidencescene-colab
d=$c/oriented-pair-search-cost
source <(sed -n '2p' "$c/learned-anchors/trial.sh")
source <(sed -n '5,7p' "$c/local-dex-visible-surface-fifth/run.sh")
bench=benchmarks/replacements/dense-rgbd-odometry
for target in '20200813_154808 932122061900 17' '20200813_154808 836212060125 17' '20200709_145837 836212060125 11'; do
 read -r recording camera object <<< "$target"
 files=("$c/dex-grasp-silhouette-transfer/inputs/$recording-$camera-"*.zip)
 for trial in control-1 candidate-1 candidate-2 control-2; do
   case "$trial" in
      control-*) repo=/home/hugh/tc/evidencescene-visible-surface; rev=3d89994371616782eb0225a93212c9ce3a306927 ;;
      *) repo=/home/hugh/tc/evidencescene-gpu-pair-search; rev=e88bf9c3c53f05f0616bd989955d21f869aa37ea ;;
   esac
   test "$(git -C "$repo" rev-parse HEAD)" = "$rev"
   export PYTHONPATH="$repo:$c/contact-landmarks/overlay"
   mkdir -p "$d/streams/$recording-$camera-$object"
   cd "$repo"
   "$c/dev-cuda-env/bin/python" "$bench/replay_dex_observations.py" "${files[0]}" sdk-cuda "$object" "$d/streams/$recording-$camera-$object/$trial.json.gz"
 done
done
