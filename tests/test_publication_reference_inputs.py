import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

BENCH = (
    Path(__file__).resolve().parents[1] / "benchmarks/replacements/dense-rgbd-odometry"
)
sys.path.insert(0, str(BENCH / "receipts/publication-e88bf9c"))
from score_complete import read_audited_pair
from verify_publication_references import check_moving_labels


def put(archive, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, io.BytesIO(data))


def test_annotation_bytes_and_roster_match_original_tar(tmp_path):
    truth = tmp_path / "truth"
    scene = truth / "development"
    scene.mkdir(parents=True)
    label = scene / "000000.json"
    label.write_bytes(b'{"value":1}\n')
    original = tmp_path / "annotations.tar.gz"
    with tarfile.open(original, "w:gz") as archive:
        put(archive, "root/development/trajectory/000000.json", label.read_bytes())
    result = check_moving_labels(original, truth, {"development": 1})
    assert result["development"]["frames"] == 1
    extra = scene / "000001.json"
    extra.write_bytes(label.read_bytes())
    with pytest.raises(ValueError, match="extra staged"):
        check_moving_labels(original, truth, {"development": 1})
    extra.unlink()
    label.write_bytes(b'{"value":2}\n')
    with pytest.raises(ValueError, match="differs from the original"):
        check_moving_labels(original, truth, {"development": 1})


def test_scoring_reads_previously_audited_bytes_for_both_arms(tmp_path):
    arms = {"sdk-cuda": b"sdk", "bundletrack": b"native"}

    def receipt(blobs):
        return {
            "raw_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
        }

    expected = receipt(arms)

    def pack(blobs):
        path = tmp_path / "paired.tar"
        with tarfile.open(path, "w") as archive:
            for name, blob in blobs.items():
                put(archive, name + ".json.gz", blob)
            put(archive, "pair.json", json.dumps(receipt(blobs)).encode())
        return path

    assert read_audited_pair(pack(arms), expected) == arms
    for arm in arms:
        changed = {**arms, arm: b"replaced after the full audit"}
        with pytest.raises(ValueError, match="changed after the full-roster audit"):
            read_audited_pair(pack(changed), expected)
