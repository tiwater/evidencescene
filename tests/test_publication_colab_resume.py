import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "benchmarks/replacements/dense-rgbd-odometry/receipts/publication-e88bf9c"
    ),
)
import colab_runtime


@pytest.mark.parametrize("unrelated_process", [False, True])
def test_resume_uses_live_worker_executable_and_bundle(
    tmp_path, monkeypatch, unrelated_process
):
    root = tmp_path / "runtime"
    bundle = "frozen-worker"
    script = (
        (tmp_path / "unrelated" if unrelated_process else root)
        / bundle
        / "publication_pair.py"
    )
    script.parent.mkdir(parents=True)
    script.write_text("import time\ntime.sleep(60)\n")
    root.mkdir(exist_ok=True)
    monkeypatch.setattr(colab_runtime, "ROOT", root)
    with subprocess.Popen([sys.executable, str(script)]) as proc:
        try:
            (root / "pid.json").write_text(json.dumps([proc.pid, "clip"]))
            state = colab_runtime.status(bundle, "")
            assert state["key"] == "clip"
            assert state["live"] is not unrelated_process
            assert state["active_bundle"] == (None if unrelated_process else bundle)
        finally:
            proc.terminate()
    assert colab_runtime.status(bundle, "")["live"] is False


def test_old_session_name_cannot_admit_a_replacement_vm(tmp_path, monkeypatch):
    import check_new_runtime

    clip = {"sha256": "abc", "targets": [4]}
    old = tmp_path / "abc-4.tar"
    old.write_text("old-boot")
    monkeypatch.setattr(
        check_new_runtime,
        "verify_packet",
        lambda path, *unused: {"boot": path.read_text()},
    )
    assert check_new_runtime.prior_admission(tmp_path, "old-boot", clip, {}) == old
    assert check_new_runtime.prior_admission(tmp_path, "new-boot", clip, {}) is None
    current = tmp_path / "new-boot" / old.name
    current.parent.mkdir()
    current.write_text("new-boot")
    assert check_new_runtime.prior_admission(tmp_path, "new-boot", clip, {}) == current


def test_registered_followup_rejects_original_measured_pair():
    from collect_colab import COMPARISONS, HERE
    from publication_pair import verify_packet

    folder = HERE / "development-admission"
    metadata = json.loads((folder / "second-t4.json").read_bytes())
    clip = dict(dataset="dex-s0", frames=metadata["frames"], targets=[metadata["target"]], sha256=metadata["packet"])
    path = folder / "second-t4.tar"
    original_roster, original = COMPARISONS["e88bf9c"].inputs()
    new_roster, followup = COMPARISONS["74e877a"].inputs()
    assert original_roster == new_roster
    assert original["workers"]["bundletrack"]["native"] == followup["workers"]["bundletrack"]["native"]
    assert verify_packet(path, clip, metadata["target"], original)["boot"] == metadata["boot"]
    with pytest.raises(ValueError, match="worker identity differs"):
        verify_packet(path, clip, metadata["target"], followup)
