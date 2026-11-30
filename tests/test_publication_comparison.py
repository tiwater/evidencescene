import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/replacements/dense-rgbd-odometry"))
from publication_comparison import publication_comparison


def score(auc, published=10, severe=0):
    return dict(auc=auc, denominator=10, published=published, over90=severe)


def test_subject_resampling_preserves_recordings_and_camera_weight():
    tracks = [("a", "1", score(.2), score(.3))] * 8
    tracks.extend([("a", "2", score(.2), score(.5)), ("b", "3", score(.2), score(.7))])
    report = publication_comparison(tracks, {(c, r) for c, r, _, _ in tracks})
    assert report["recording_mean_paired_auc_gain"] == pytest.approx(.3)
    assert report["paired_cluster_bootstrap_95pct"] == pytest.approx([.2, .5])
    assert report["leave_one_cluster_out"] == pytest.approx({"a": .5, "b": .2})
    assert report["passes_accuracy_and_reliability_gates"]


@pytest.mark.parametrize("candidate", [score(.5, 9), score(.5, 10, 1), score(0, 0)])
def test_more_abstentions_or_severe_errors_block_accuracy_claim(candidate):
    tracks = [(key, key, score(.2), candidate) for key in ["a", "b"]]
    result = publication_comparison(tracks, {("a", "a"), ("b", "b")})
    assert not result["passes_accuracy_and_reliability_gates"]
    if not candidate["published"]:
        assert result["frame_counts_and_rates"]["candidate"]["severe_per_published"] is None
