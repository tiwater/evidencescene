"""Time local publication and exact-category reads of the retained COCO128 proposals."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from PIL import Image
import yaml

from evidencescene.spatial_state import ImageCandidate, SceneStore, SemanticObservation


def run(archive, config, receipts):
    metadata = json.loads((receipts / "summary.json").read_bytes())
    for path, key in ((archive, "archive_sha256"), (config, "class_config_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata[key]:
            raise ValueError(f"Input digest mismatch: {path.name}")
    names = yaml.safe_load(config.read_bytes())["names"]
    categories = [names[i] for i in range(80)]
    store = SceneStore("coco-image")
    precision = metadata.get("cpu_precision")
    recorded_precision = {"bfloat16": "cpu_bfloat16_autocast", "float32": "cpu_float32", None: None}[precision]
    if metadata.get("device") == "cuda":
        recorded_precision = "cuda_float32"
    rows = []
    with ZipFile(archive) as data, gzip.open(receipts / "frames.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            rgb = data.read(row["image"])
            if hashlib.sha256(rgb).hexdigest() != row["rgb_sha256"]:
                raise ValueError("RGB mismatch")
            width, height = Image.open(io.BytesIO(rgb)).size
            view = SemanticObservation("current-image", row["rgb_sha256"], metadata["model"],
                                       metadata["revision"], width, height,
                                       tuple(ImageCandidate(label, tuple(box)) for label, box in row["predictions"]),
                                       inference_precision=recorded_precision)
            start = perf_counter_ns()
            published = store.publish_semantics(store.snapshot().cursor, view)
            publication = perf_counter_ns() - start
            times = []
            counts = []
            for name in categories:
                start = perf_counter_ns()
                snap = store.snapshot()
                hits = tuple(snap.iter_candidates(name))
                times.append(perf_counter_ns()-start)
                counts.append(len(hits))
                if snap.cursor != published.cursor or any(src.observation_id != view.observation_id
                                                          for src, _, _ in hits):
                    raise ValueError("Query returned a result from another revision")
            if (sum(n > 0 for n in counts) != row["counts"]["returned_categories"]
                    or sum(counts) != row["counts"]["predictions_in_vocabulary"]):
                raise ValueError("Query output differs from the recorded inference run")
            rows.append({"image": row["image"], "revision": snap.cursor.revision, "publish_ns": publication,
                         "category_query_ns": times, "hit_counts": counts})
    if len(rows) != metadata["images"] or len(rows) != 128:
        raise ValueError("Incomplete inventory")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "config", "receipts", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    measured = run(args.archive, args.config, args.receipts)
    with gzip.open(args.output, "xt") as out:
        for row in measured:
            print(json.dumps(row), file=out)
