"""Use Vicon and scanned mesh surfaces to score all three completed lateral-pose replays."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from qualify import score
from suite_common import default_paths, load_laval_reference, sample_mesh_surface_points


def read_poses(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(source, sdk):
    results = {}
    for scene in ("clock-hard", "clock-full", "cookiejar"):
        filename = source / (scene + ".json.gz")
        packet = read_poses(filename)
        original = sdk / scene / "poses.json.gz"
        baseline = json.loads((sdk / scene / "score.json").read_bytes())
        assert packet["parent_pose_sha256"] == hashlib.sha256(original.read_bytes()).hexdigest()
        assert packet["decoded_inputs_sha256"] == baseline["decoded_inputs_sha256"]
        parent, trial = [], []
        for row, a, b in zip(packet["observations"], read_poses(original), packet["poses"], strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                a, b = np.array(a), np.array(b)
                assert np.array_equal(a[:, :3], b[:, :3]) and np.array_equal(a[2:, 3], b[2:, 3])
                if "shift_m" not in row:
                    assert np.array_equal(a, b)
            parent.append(a)
            trial.append(b)
        refs, mesh = load_laval_reference(default_paths()["laval_root"] / scene, len(parent))
        assert baseline["model_sha256"] == hashlib.sha256(mesh.read_bytes()).hexdigest()
        points = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
        a, b = (score(poses, refs, points) for poses in (parent, trial))
        for key in ("published", "denominator", "over90", "auc"):
            assert np.isclose(a[key], baseline["candidate"][key], atol=1e-12, rtol=0)
        results[scene] = dict(adjusted=sum("shift_m" in x for x in packet["observations"]),
                              parent=a, trial=b, native_auc=baseline["bundletrack"]["auc"],
                              auc_difference=b["auc"]-a["auc"], trajectory_sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("sdk", type=Path)
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
