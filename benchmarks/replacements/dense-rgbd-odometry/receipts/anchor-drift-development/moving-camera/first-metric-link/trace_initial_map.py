"""Trace map initialization and recovery on an opened recording without changing the returned values."""

import argparse
import gzip
import json
import runpy
import sys
from pathlib import Path

from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking._multiview_edges import EdgeKeyframes
from evidencescene.tracking._multiview_registration import PatchKeyframes


def trace(replay, inputs, out, scene, target):
    rows = []
    events = []

    def record(cls, method, callback):
        original = getattr(cls, method)

        def wrapped(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            events.append(dict(method=method, **callback(self, args, result)))
            return result

        setattr(cls, method, wrapped)

    record(
        EdgeKeyframes,
        "track_observation",
        lambda s, a, r: dict(pose=r is not None, views=len(s.views), bank=len(s.bank)),
    )
    record(
        PatchKeyframes,
        "pair",
        lambda s, a, r: dict(found=r is not None, matched_anchor=a[0][-1]),
    )
    record(
        MultiviewRgbdBackend,
        "_check_motion",
        lambda s, a, r: dict(
            input_pose=a[1] is not None,
            pose=r[0] is not None,
            decision=(r[1] or {}).get("method"),
        ),
    )
    for key in ("_recover_gap", "_recover_occluded_shape"):
        record(
            MultiviewRgbdBackend,
            key,
            lambda s, a, r: dict(
                pose=r[0] is not None, evidence=(r[1] or {}).get("method")
            ),
        )
    record(
        MultiviewRgbdBackend,
        "_start_measured_map",
        lambda s, a, r: dict(pose=r is not None, evidence=a[1][1].get("method")),
    )
    if hasattr(MultiviewRgbdBackend, "_retain_cycle_anchor"):
        record(
            MultiviewRgbdBackend,
            "_retain_cycle_anchor",
            lambda s, a, r: dict(
                earlier_frame=a[1].frame_index,
                retained=a[1].frame_index in a[0].retained_anchor_indices(),
                bank=len(a[0].bank),
                views=len(a[0].views),
            ),
        )
    from evidencescene.tracking import _multiview_registration as registration

    def instrument_solver(fn, label):
        def measured(*args, **kwargs):
            result = fn(*args, **kwargs)
            events.append(dict(method=label, pose=result is not None))
            return result

        return measured

    for name in ("register", "recover_pose"):
        setattr(registration, name, instrument_solver(getattr(registration, name), name))
    record(registration.LandmarkViews, "_fit", lambda s, a, r: dict(pose=r is not None))
    original = MultiviewRgbdBackend.track_registered

    def update(self, frame):
        events.clear()
        result = original(self, frame)
        rows.append(
            dict(
                frame=self._index - 1,
                pose=result["camera_from_object"] is not None,
                temporal=(result.get("temporal_evidence") or {}).get("method"),
                anchor=None
                if self._last_measured_pose is None
                else self._last_measured_pose[2],
                reference_pending=self._awaits_measured_link,
                rejection_pending=self._rejected_update is not None,
                events=list(events),
            )
        )
        return result

    MultiviewRgbdBackend.track_registered = update
    sys.path.insert(0, str(replay.parent))
    sys.argv = [
        str(replay),
        "--development-group",
        scene,
        "run",
        str(inputs),
        str(out),
        "--scene",
        scene,
        "--target",
        target,
        "--backend",
        "sdk-cuda",
        "--measure-resources",
    ]
    runpy.run_path(str(replay), run_name="__main__")
    (out / "trace.json.gz").write_bytes(
        gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "inputs", "out"):
        p.add_argument(name, type=Path)
    for name in ("scene", "target"):
        p.add_argument(name)
    trace(**vars(p.parse_args()))
