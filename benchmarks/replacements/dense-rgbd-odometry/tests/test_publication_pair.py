import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[4]
        / "benchmarks/replacements/dense-rgbd-odometry"
    ),
)
from publication_pair import ARMS, audit_blobs


def fixture():
    clip = {"dataset": "dex-s0", "frames": 2, "targets": [1], "sha256": "a" * 64}
    lock = {
        "gpu": {"name": "T4", "driver": "1"},
        "workers": {arm: {"backend": arm} for arm in ARMS},
    }
    rows = {
        arm: {
            "backend": arm,
            "frames": 2,
            "target": 1,
            "poses": [None, None],
            "update_ms": [2, 3],
            "archive_sha256": clip["sha256"],
            "decoded_inputs_sha256": "b" * 64,
            "host_boot_sha256": "c" * 64,
            "implementation": lock["workers"][arm],
            "gpu": dict(uuid="GPU-A", **lock["gpu"]),
            "gpu_usage": {"gpu_samples": 1, "sampled_gpu_peak_mib": 64},
            "stream_elapsed_s": 1,
            "cold_start_to_first_output_s": 0.1,
            "peak_rss_kib": 100,
        }
        for arm in ARMS
    }
    return clip, lock, rows


def audit(clip, lock, rows):
    blobs = {arm: gzip.compress(json.dumps(row).encode()) for arm, row in rows.items()}
    return audit_blobs(clip, 1, blobs, lock)


def test_accept_measured_pair_and_retain_checksums():
    clip, lock, rows = fixture()
    assert set(audit(clip, lock, rows)["raw_sha256"]) == set(ARMS)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target", 2),
        ("poses", [None]),
        ("archive_sha256", "e" * 64),
        ("host_boot_sha256", "d" * 64),
        ("decoded_inputs_sha256", "f" * 64),
        ("implementation", {"weights": "changed"}),
        ("gpu", {"uuid": "different", "name": "T4", "driver": "1"}),
        ("update_ms", [1]),
        ("peak_rss_kib", 0),
        ("stream_elapsed_s", float("nan")),
    ],
)
def test_reject_unmatched_or_incomplete_pair(field, value):
    clip, lock, rows = fixture()
    rows["bundletrack"][field] = value
    with pytest.raises(ValueError):
        audit(clip, lock, rows)


def test_never_visible_slot_checked_against_mask_roster():
    clip, lock, rows = fixture()
    clip.update(dataset="ycb-m", session="scene", first_visible={1: None})
    for row in rows.values():
        for field in ("gpu", "gpu_usage", "update_ms", "implementation"):
            del row[field]
        row.update(scene="scene", object=1, first_visible=None)
    assert audit(clip, lock, rows)["target"] == 1
    clip["first_visible"][1] = 1
    with pytest.raises(ValueError):
        audit(clip, lock, rows)
