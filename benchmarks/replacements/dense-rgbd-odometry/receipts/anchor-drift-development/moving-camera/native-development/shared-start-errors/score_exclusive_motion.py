"""Measure physical motion and incremental tracking during exclusive published intervals."""

from contextlib import ExitStack
import gzip
import itertools
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from changed_dex_errors import dex_frames, polar_so3
from combined_dex_native import OUT, MODES
from first_output_fallback import PC, raw
from score_transfer import full_score, scoring_data
from test_descriptor_motion import enrollment


def measure(p, truth, cloud):
    delta = apply(p, cloud) - apply(truth, cloud)
    deg = np.degrees(
        np.arccos(np.clip((np.trace(p[:3, :3].T @ truth[:3, :3]) - 1) / 2, -1, 1))
    )
    return dict(
        angle_deg=float(deg), add_mm=float(1000 * np.linalg.norm(delta, axis=1).mean())
    )


def apply(p, points):
    return points @ p[:3, :3].T + p[:3, 3]


def intervals(a, b, truth, mesh, name, arm):
    pa, pb = [list(map(polar_so3, d["poses"])) for d in (a, b)]
    for d, poses in ((a, pa), (b, pb)):
        dex_frames(poses, truth, mesh, full_score(d["poses"], truth, mesh))
    if pa[0] is None:
        return []
    from0 = np.linalg.solve(pa[0], truth[0])

    def usable(i):
        return pa[i] is not None and truth[i] is not None

    only = [
        i for i in range(1, len(pa)) if usable(i) and (pb[0] is None or pb[i] is None)
    ]
    out = []
    for _, group in itertools.groupby(
        enumerate(only), lambda entry: entry[1] - entry[0]
    ):
        frames = [i for _, i in group]
        start = frames[0]
        previous = next(
            (i for i in range(start - 1, -1, -1) if usable(i) and pb[i] is not None),
            None,
        )
        data = []
        for i in frames:
            actual = measure(pa[i] @ from0, truth[i], mesh)
            fixed = measure(pa[start] @ from0, truth[i], mesh)
            true_motion = measure(truth[start], truth[i], mesh)
            item = dict(
                frame=i,
                issued=actual,
                hold_first_of_interval=fixed,
                reference_motion_since_first=true_motion,
            )
            if previous is not None:
                item["hold_last_shared"] = measure(pa[previous] @ from0, truth[i], mesh)
                item["reference_since_last_shared"] = measure(
                    truth[previous], truth[i], mesh
                )
            data.append(item)
        out.append(
            dict(
                stream=name,
                exclusive_owner=arm,
                start=start,
                previous_shared=previous,
                frames=data,
            )
        )
    return out


def run(cache, complete):
    folders = [OUT, PC / "combined-dex-native-additional"] if complete else [OUT]
    result = []
    meshes = {}
    with ExitStack() as stack:
        catalog = {}
        for folder in folders:
            manifest = json.loads((folder / "manifest.json").read_bytes())
            ar = stack.enter_context(tarfile.open(folder / "trajectories.tar.gz"))
            catalog.update({r["stream"]: (ar, r) for r in manifest["tracks"]})
        for name, folder, _, ord, meta, _, sha in enrollment(cache, "transfer", stack):
            if name not in catalog:
                continue
            ar, r = catalog[name]
            runs = {
                m: raw(ar, x["member"], x["sha256"]) for m, x in r["returns"].items()
            }
            s, t, cam, obj = name.split("/")
            truth, mesh = scoring_data(
                cache,
                folder,
                s,
                t,
                cam,
                int(obj.split(".")[0]),
                ord["frames"],
                meta,
                meshes,
            )
            for m in MODES[:2]:
                for left, right in ((m, "combined"), ("combined", m)):
                    for entry in intervals(
                        runs[left], runs[right], truth, mesh, name, left
                    ):
                        result.append(dict(comparator=m, **entry))
    (folders[-1] / "exclusive-motion.json.gz").write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    )
    for r in sorted(
        (r for r in result if r["exclusive_owner"] == "bundletrack"),
        key=lambda r: -len(r["frames"]),
    )[:3]:
        rows = r["frames"]
        print(
            r["stream"],
            len(rows),
            [
                (k, round(np.median([v[k]["add_mm"] for v in rows]), 2))
                for k in (
                    "issued",
                    "hold_first_of_interval",
                    "reference_motion_since_first",
                )
            ],
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] == ["complete"])
