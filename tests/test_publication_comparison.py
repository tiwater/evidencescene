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


def test_end_to_end_includes_cold_start_and_all_tracker_calls():
    from publication_comparison import stream_receipt

    run = dict(stream_elapsed_s=1., cold_start_to_first_output_s=.4, update_ms=[100, 200])
    assert stream_receipt(run, 2)["stream_frames"] == 2
    with pytest.raises(ValueError):
        stream_receipt({**run, "update_ms": [900, 200]}, 2)


def test_pooled_time_weights_each_update_and_includes_abstaining_workers():
    from publication_comparison import stream_performance, stream_receipt

    first = stream_receipt(dict(stream_elapsed_s=2.,cold_start_to_first_output_s=.5,
                                update_ms=[100,10,10,10,10]), 5)
    second = stream_receipt(dict(stream_elapsed_s=3.,cold_start_to_first_output_s=.75,
                                 update_ms=[100,1000]), 2)
    result = stream_performance([dict(first,postinitial_calls=4), dict(second,postinitial_calls=1)], 3)
    assert result["decode_to_pose_fps"] == pytest.approx(7/5)
    assert result["scorable_postinitial_poses_per_second"] == pytest.approx(3/5)
    assert result["steady_tracker_update_p50_p95_ms"] == pytest.approx([10,802])
    assert stream_performance([{}, first], 3) is None


def test_reusing_native_trajectory_preserves_executable_and_native_identity(tmp_path):
    from score_dex_pair import score_pair, verify_replay_sources

    original = {"pinned_bundletrack_runner.py": "native", "multiview_rgbd.py": "old"}
    updated = dict(original, **{"multiview_rgbd.py": "new", "_bidirectional_surface.py": "gpu"})
    verify_replay_sources(updated, original, reused_native=True)
    with pytest.raises(ValueError):
        verify_replay_sources(updated, original, reused_native=False)
    for filename in ("pinned_bundletrack_runner.py", "replay_dex_observations.py", "bundletrack_live_input.py"):
        with pytest.raises(ValueError):
            verify_replay_sources(dict(updated, **{filename: "different"}), original, reused_native=True)
    path = tmp_path/"native.json.gz"
    path.write_bytes(b"substituted control")
    with pytest.raises(ValueError, match="archived"):
        score_pair(None, None, None, None, [None,path], "bundletrack", archived_native_sha256="0"*64)


def test_only_exact_sdk_metadata_replay_change_is_accepted_with_archived_native():
    from score_dex_pair import verify_replay_sources

    before = {"replay_dex_observations.py": "9c16184f5851027daaf483cc94d4c107a077c3a63b1a9913f699c66ef911a522"}
    after = {"replay_dex_observations.py": "60e5c08358e9b083f3f711e292b7e620f0167dcb718c4bc4ef79ab3c08f3019d"}
    verify_replay_sources(after, before, True)
    for candidate, control, reuse in ((after, before, False), (before, after, True),
                                      (after, {"replay_dex_observations.py": "other"}, True)):
        with pytest.raises(ValueError):
            verify_replay_sources(candidate, control, reuse)
