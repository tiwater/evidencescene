import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmarks/replacements/dense-rgbd-odometry"))
from frozen_pose_workers import freeze, identity_digest, verify_raw, verify_row


def test_freeze_pure_sensor_worker_rejects_neural_weights():
    repo = Path(__file__).resolve().parents[4]
    measured = {
        "gpu": {"name": "NVIDIA L4", "driver": "550.54.15"},
        "workers": {
            "bundletrack": {
                "backend": "bundletrack",
                "libraries": {"opencv": "5.1.0", "torch": "2.8.0"},
                "native": {"build_binaries": {"libMY_CUDA_LIB.so": "b8d6"}},
            },
            "sdk-cuda": {
                "backend": "sdk-cuda",
                "libraries": {"opencv": "5.1.0", "cupy": "14.2.0"},
            },
        },
    }
    with pytest.raises(ValueError, match="missing GPU tracker model hashes"):
        freeze(repo, "HEAD", "HEAD", measured, pure_sensor=False)
    locked = freeze(repo, "HEAD", "HEAD", measured, pure_sensor=True)
    assert "metric_depth_prior" not in locked["workers"]["sdk-cuda"]
    assert "_grasp_reacquire.py" in locked["workers"]["sdk-cuda"]["python_sources"]
    assert "_scene_motion_link.py" in locked["workers"]["sdk-cuda"]["python_sources"]
    assert "_sparse_init_bridge.py" in locked["workers"]["sdk-cuda"]["python_sources"]
    contaminated = copy.deepcopy(measured)
    contaminated["workers"]["sdk-cuda"]["flow_weights_sha256"] = "deadbeef"
    with pytest.raises(ValueError, match="unexpected external neural weights"):
        freeze(repo, "HEAD", "HEAD", contaminated, pure_sensor=True)


def test_raw_and_score_bind_measurements_to_registered_workers():
    lock = {
        "workers": {
            "bundletrack": {"backend": "bundletrack", "native": {"binary": "old"}},
            "sdk-cuda": {"backend": "sdk-cuda", "python_sources": {"pose.py": "A"}, "weights": "B"},
        },
        "gpu": {"name": "T4", "driver": "580"},
    }
    def score(workers, gpu):
        return {"implementation_sha256": {k: identity_digest(v) for k, v in workers.items()}, "gpu": gpu}

    for arm, worker in lock["workers"].items():
        raw = {"backend": arm, "gpu": dict(lock["gpu"], uuid="paired-device"), "implementation": worker}
        verify_raw(lock, arm, raw)
        with pytest.raises(ValueError, match="worker identity"):
            verify_raw(lock, arm, dict(raw, backend="other"))

    verify_row(lock, score(lock["workers"], lock["gpu"]))
    for arm, field in (("bundletrack", "native"), ("sdk-cuda", "weights"), ("sdk-cuda", "python_sources")):
        wrong = copy.deepcopy(lock["workers"])
        wrong[arm][field] = "substitution"
        with pytest.raises(ValueError, match="worker source"):
            verify_row(lock, score(wrong, lock["gpu"]))
        with pytest.raises(ValueError, match="worker identity"):
            verify_raw(lock, arm, {"backend": arm, "gpu": lock["gpu"], "implementation": wrong[arm]})
    with pytest.raises(ValueError, match="GPU model or driver"):
        verify_row(lock, score(lock["workers"], dict(lock["gpu"], driver="other")))
