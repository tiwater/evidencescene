set -eu
cd "$HOME/.cache/evidencescene-colab"
source <(sed -n '2p' learned-anchors/trial.sh)
source <(sed -n '5,7p' local-dex-pairs-e88bf9c-fifth/run.sh)
exec dev-cuda-env/bin/python open-sixth-e88bf9c/replay.py
