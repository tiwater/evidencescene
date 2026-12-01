"""Aggregate fresh-process, alternating-order parent and candidate runs on the registered 11 tracks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np


def run(work):
    rows = json.loads((work / "paired.json").read_bytes())
    if len(rows) != 11 or sum(r["frames"] for r in rows) != 804:
        raise ValueError("incomplete paired roster")
    result = {}
    for arm in ("parent", "trial"):
        updates = []
        for i, r in enumerate(rows):
            order = ["parent", "trial"] if i % 2 == 0 else ["trial", "parent"]
            if r["order"] != order:
                raise ValueError("incorrect worker order")
            blob = (work / "actual" / arm / r["group"] / r["stream"]).read_bytes()
            if hashlib.sha256(blob).hexdigest() != r["resources"][arm]["trajectory_sha256"]:
                raise ValueError("different trajectory")
            raw = json.loads(gzip.decompress(blob))
            updates.extend(raw["update_ms"])
        if len(updates) != 804:
            raise ValueError("incomplete timing")
        measures = [r["resources"][arm] for r in rows]
        wall = sum(v["process_wall_s"] for v in measures)
        stream = sum(v["stream_elapsed_s"] for v in measures)
        result[arm] = dict(process_wall_s=wall, process_fps=804/wall, stream_fps=804/stream,
                           update_ms_p50_p95=np.percentile(updates, [50, 95]).tolist(),
                           peak_sampled_gpu_mib=max(v["gpu_mib"] for v in measures),
                           peak_rss_mib=max(v["rss_mib"] for v in measures))
    return dict(parent="74e877a", trial="9c24372", measurements=result, tracks=rows)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("work", type=Path)
    print(json.dumps(run(args.parse_args().work), indent=2, allow_nan=False))
