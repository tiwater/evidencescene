"""Publish the most recent entity PLY while the producer continues committing snapshots."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Thread


class LiveGeometry:
    def __init__(self, path, export):
        self.path = Path(path)
        self._export = export
        self._condition = Condition()
        self._pending = None
        self._closing = False
        self._error = None
        self.skipped = 0
        self.written = 0
        self.last_cursor = None
        self._thread = Thread(target=self._run, name="scene-ply-export")

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def submit(self, snapshot, entity):
        with self._condition:
            if self._error is not None:
                raise RuntimeError("PLY export failed") from self._error
            if self._closing:
                raise RuntimeError("PLY exporter is closed")
            if self._pending is not None:
                self.skipped += 1
            self._pending = snapshot, entity
            self._condition.notify()

    def _run(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closing or self._pending is not None)
                    if self._pending is None:
                        return
                    snapshot, entity = self._pending
                    self._pending = None
                with NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
                    temp = Path(tmp.name)
                try:
                    self._export(snapshot, entity, temp)
                    os.replace(temp, self.path)
                finally:
                    temp.unlink(missing_ok=True)
                self.written += 1
                self.last_cursor = snapshot.cursor
                del snapshot
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._pending = None

    def __exit__(self, exc_type, exc_value, traceback):
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._thread.join()
        if self._error is not None and exc_type is None:
            raise RuntimeError("PLY export failed") from self._error
