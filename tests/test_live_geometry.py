from threading import Event
from types import SimpleNamespace

import pytest

from examples.live_geometry import LiveGeometry


def test_slow_export_does_not_block_submissions_and_drains_latest_snapshot(tmp_path):
    entered, release = Event(), Event()
    path = tmp_path / "live.ply"
    path.write_text("previous complete file")

    def export(snapshot, entity, temp):
        temp.write_text("in progress")
        if snapshot.cursor == 1:
            entered.set()
            assert release.wait(3)
        temp.write_text(f"{entity} {snapshot.cursor}")

    with LiveGeometry(path, export) as live:
        live.submit(SimpleNamespace(cursor=1), "cup")
        assert entered.wait(3)
        try:
            for cursor in range(2, 21):
                live.submit(SimpleNamespace(cursor=cursor), "cup")
            assert path.read_text() == "previous complete file"
        finally:
            release.set()
    assert (path.read_text(), live.last_cursor, live.written, live.skipped) == ("cup 20", 20, 2, 18)


def test_failed_export_preserves_completed_file_and_reports_failure(tmp_path):
    path = tmp_path / "live.ply"
    path.write_text("complete")

    def fail(snapshot, entity, temp):
        temp.write_text("partial")
        raise OSError("disk full")

    with pytest.raises(RuntimeError, match="PLY export failed") as error:
        with LiveGeometry(path, fail) as live:
            live.submit(SimpleNamespace(cursor=1), "cup")
    assert isinstance(error.value.__cause__, OSError)
    assert path.read_text() == "complete" and list(tmp_path.iterdir()) == [path]
