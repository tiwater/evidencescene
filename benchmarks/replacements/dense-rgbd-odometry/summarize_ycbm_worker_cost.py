"""Pool measured worker timings for complete paired development recordings."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np


def summarize(folder):
    streams = {"control": [], "candidate": []}
    paired_stream_recordings = []
    omitted_recordings = []
    report = json.loads((folder / "summary.json").read_text())
    for scene in sorted(report["scenes"]):
        here = folder / scene
        rows = json.loads((here / "paired-score.json").read_text())
        usable = []
        with ExitStack() as stack:
            packs = {arm: stack.enter_context(tarfile.open(here / (arm + "-tracks.tar.gz"))) for arm in streams}
            for row in rows:
                if row["first_visible"] is None:
                    continue
                pair = {}
                for arm in streams:
                    blob = packs[arm].extractfile(row["object"] + ".json.gz").read()
                    if hashlib.sha256(blob).hexdigest() != row[arm + "_sha256"]:
                        raise ValueError("trajectory checksum mismatch")
                    run = json.loads(gzip.decompress(blob))
                    if (run["gpu"]["uuid"] != report["gpu"][0] or
                            run["host_boot_sha256"] != report["boot_id_sha256"] or
                            len(run["update_ms"]) != row["frames"] - row["first_visible"]):
                        raise ValueError("unpaired hardware or timing coverage")
                    streams[arm].append((scene, run))
                    pair[arm] = run
                usable.append(all(run.get("stream_elapsed_s", 0) > 0 for run in pair.values()))
        if usable and all(usable):
            paired_stream_recordings.append(scene)
        else:
            omitted_recordings.append(scene)
    result = dict(gpu=report["gpu"], paired_stream_recordings=paired_stream_recordings,
                  recordings_without_paired_stream_timing=omitted_recordings)
    for arm, rows in streams.items():
        measured = [run for scene, run in rows if scene in paired_stream_recordings]
        elapsed = sum(run["stream_elapsed_s"] for run in measured)
        frames = sum(len(run["update_ms"]) for run in measured)
        updates = [t for _, run in rows for t in run["update_ms"][1:]]
        result[arm] = dict(visible_tracks=len(rows), stream_timed_tracks=len(measured),
                           stream_calls=frames, stream_seconds=elapsed, stream_fps=frames/elapsed if elapsed else None,
                           steady_calls=len(updates), steady_p50_p95_ms=np.percentile(updates, [50, 95]).tolist(),
                           max_sampled_worker_gpu_mib=max(run["gpu_usage"]["sampled_gpu_peak_mib"] for _, run in rows),
                           max_worker_peak_rss_kib=max(run["peak_rss_kib"] for _, run in rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.folder), indent=2, allow_nan=False) + "\n")
