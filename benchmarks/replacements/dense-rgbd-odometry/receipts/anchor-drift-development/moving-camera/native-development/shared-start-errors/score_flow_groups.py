"""Score the individual and grouped-flow decisions against independent labels after the capture."""

import gzip
import json
from pathlib import Path
import sys
import tarfile

from changed_dex_errors import dex_frames, polar_so3, scoring_data
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score


def run(cache):
    panel = HERE / "expanded-source-grasped"
    result = json.loads(gzip.decompress((panel / "batched-flow.json.gz").read_bytes()))
    mesh_cache = {}
    summary = {}
    catalog = catalog_inputs()
    with tarfile.open(HERE / "reciprocal-guarded-grasped/grasped-trajectories.tar.gz") as archive:
        for size in ("1", "2", "4"):
            rows = result["rows"]
            arms = [r["arms"][size] for r in rows]
            changes = []
            for r in rows:
                choice = r["arms"][size]["selected"]
                if choice is None:
                    continue
                raw = json.loads(gzip.decompress(archive.extractfile(r["stream"]).read()))
                subject, session, camera, file = r["stream"].split("/")
                key = subject, session, camera, int(file.split(".")[0])
                folder, spec = catalog[key]
                truth, mesh = scoring_data(cache, folder, *key, raw["frames"], spec, mesh_cache)
                poses = list(raw["poses"])
                frame = r["frame"]
                if poses[frame] is not None:
                    raise ValueError("original trajectory already published a pose")
                poses[frame] = choice["pose"]
                errors = dex_frames([polar_so3(p) for p in poses], truth, mesh, full_score(poses, truth, mesh))
                changes.append(dict(stream=r["stream"], frame=frame, sources=choice["sources"], errors=errors[frame]))
            matches = [(a, b) for r in rows for a, b in zip(r["arms"]["1"]["sources"], r["arms"][size]["sources"], strict=True)]
            summary[size] = dict(elapsed_s=sum(a["ms"] for a in arms) / 1000, max_torch_allocated_mib=max(a["torch_peak_mib"] for a in arms),
                                 pairs=len(matches), identical_matches=sum(b["exact_matches"] for a, b in matches),
                                 identical_fit_decisions=sum(a["fit"] == b["fit"] for a, b in matches),
                                 admitted_fits=sum(b["fit"] for a, b in matches), targets=len(arms),
                                 identical_pose_decisions=sum(a["exact_pose"] for a in arms), recovered=changes)
    return dict(gpu=result["gpu"], torch=result["torch"], arms=summary)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
