import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "benchmarks/replacements/dense-rgbd-odometry"
    ),
)
from score_ycbm_common_start import compare_track


def translated(x):
    t = np.eye(4)
    t[0, 3] = x
    return t


def test_shared_start_removes_independent_object_gauges_and_preserves_abstentions():
    truth = [translated(i * 0.01) for i in range(5)]
    poses = {
        "control": [None, translated(4.01), translated(4.02), None, translated(4.04)],
        "candidate": [translated(-2.0 + i * 0.01) for i in range(5)],
    }
    truth[2] = None
    result = compare_track(poses, truth, 0, np.eye(3))
    assert result["shared_anchor"] == 1
    assert result["omitted_labeled_frames"] == 1
    assert result["primary"]["control"]["published"] == 0
    assert result["raw_postinitial"]["control"] == 3
    assert result["common"]["control"]["denominator"] == 2
    assert result["common"]["control"]["auc"] == pytest.approx(0.5)
    assert result["common"]["candidate"]["auc"] == pytest.approx(1.0)


def test_unshared_and_last_only_shared_poses_stay_in_accounting():
    truth = [translated(0), translated(0.01)]
    poses = {"control": [None, translated(0)], "candidate": [translated(0), None]}
    result = compare_track(poses, truth, 0, np.eye(3))
    assert result["status"] == "no_shared_anchor"
    assert result["omitted_labeled_frames"] == 1
    poses["candidate"][1] = translated(0)
    result = compare_track(poses, truth, 0, np.eye(3))
    assert result["status"] == "no_subsequent_labels"
    assert result["common"]["candidate"]["auc"] is None
