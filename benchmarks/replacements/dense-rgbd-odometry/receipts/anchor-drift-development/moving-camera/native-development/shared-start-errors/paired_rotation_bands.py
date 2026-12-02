"""Tabulate both trackers' errors and omissions on identical labeled development frames."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys


def band(row):
    angle = row.get("angle_deg")
    if angle is None:
        return "omitted"
    if angle <= 15:
        return "through15"
    if angle <= 45:
        return "over15_through45"
    if angle <= 90:
        return "over45_through90"
    return "over90"


def compare(path):
    tracks = json.loads(gzip.decompress(path.read_bytes()))["tracks"]
    table, recordings = Counter(), {}
    examples = []
    for name, frames in tracks.items():
        recording = "/".join(name.split("/")[:2])
        counts = recordings.setdefault(recording, Counter())
        for r in frames:
            p, n = band(r["pure"]), band(r["native"])
            key = f"{p}/{n}"
            counts[key] += 1
            table[key] += 1
            if p.startswith(("over45", "over90")) and n == "through15":
                examples.append(dict(stream=name, frame=r["frame"], pure=r["pure"], native=r["native"]))
    if sum(table.values()) != sum(map(len, tracks.values())):
        raise ValueError("incomplete paired frames")
    return dict(axes=["pure", "native"], degrees=[15,45,90], tracks=len(tracks), counts=table,
                per_recording=recordings, primary_large_native_small=examples)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = {group: compare(root / file) for group,file in
              (("original", "coverage-original.json.gz"), ("transfer", "coverage.json.gz"))}
    (root/"paired-rotation-bands.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
