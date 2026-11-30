import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/replacements/dense-rgbd-odometry"))
from frozen_pose_workers import identity_digest, verify_raw, verify_row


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
