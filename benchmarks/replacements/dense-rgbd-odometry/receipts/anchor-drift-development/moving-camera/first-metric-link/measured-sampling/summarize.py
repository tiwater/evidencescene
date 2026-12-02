"""Compare both ways to sample foreground ranges at identical observation intervals."""

import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def index(path, moving_camera):
    rows = json.loads(gzip.decompress(path.read_bytes()))
    intervals = {}
    for row in rows:
        if moving_camera:
            track = (row["scene"], row["target"])
        else:
            track = tuple(row["key"])
        for frame in row["frames"]:
            times = (
                (frame["frame"],)
                if moving_camera
                else (frame["first"], frame["current"])
            )
            key = (*track, *times)
            if key in intervals:
                raise ValueError("duplicate interval")
            intervals[key] = frame
    return intervals


def run():
    out = {}
    for moving_camera, name in [(True, "flow"), (False, "grasp")]:
        old, new = [
            index(p / (name + ".json.gz"), moving_camera) for p in (HERE.parent, HERE)
        ]
        if old.keys() != new.keys():
            raise ValueError("different intervals")
        truth = index(HERE.parent / "links.json.gz", True) if moving_camera else old
        if truth.keys() != old.keys():
            raise ValueError("missing reference")
        field = "background_verified" if moving_camera else "checked"
        accepted, extra = [], []
        for key, row in new.items():
            reference = truth[key]
            error = (
                reference["reference"].get("background")
                if moving_camera
                else reference["stationary_error"]
            )
            if not moving_camera and error != row["stationary_error"]:
                raise ValueError("different motion annotation")
            if not (old[key].get(field) or row.get(field)):
                continue
            record = dict(
                interval=key, reference_error=error, measured_cells=row.get("cells")
            )
            accepted.append(record)
            if not old[key].get(field):
                extra.append(record)
        label = [
            r["reference_error"] for r in accepted if r["reference_error"] is not None
        ]
        out[name] = dict(
            intervals=len(old),
            accepted=len(accepted),
            added=extra,
            with_reference=len(label),
            above_25mm=sum(r["center_mm"] > 25 for r in label),
            above_25deg=sum(r["angle_deg"] > 25 for r in label),
            max_center_mm=max(r["center_mm"] for r in label),
            max_angle_deg=max(r["angle_deg"] for r in label),
        )
        if moving_camera:
            out[name]["shifted_acceptances"] = sum(
                bool(
                    old[k].get("shifted_background_verified")
                    or v.get("shifted_background_verified")
                )
                for k, v in new.items()
            )
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
