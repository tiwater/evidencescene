"""Check recovery at the bounded change-history boundary with recorded image inventories."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from evidencescene.spatial_state import ImageCandidate, SceneStore, SemanticObservation


def check(archive, receipts):
    metadata = json.loads((receipts / "summary.json").read_bytes())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != metadata["archive_sha256"]:
        raise ValueError("Unexpected image archive")
    capacity = 8
    store = SceneStore("camera", max_history=capacity)
    head = store.snapshot()
    cursors = {n: head.cursor for n in (1, capacity, capacity + 1)}
    report = {n: dict(reads=0, resnapshots=0, changes_received=0) for n in cursors}
    with ZipFile(archive) as images, gzip.open(receipts / "frames.jsonl.gz", "rt") as frames:
        for revision, line in enumerate(frames, start=1):
            frame = json.loads(line)
            rgb = images.read(frame["image"])
            if hashlib.sha256(rgb).hexdigest() != frame["rgb_sha256"]:
                raise ValueError("Wrong image digest")
            with Image.open(io.BytesIO(rgb)) as image:
                width, height = image.size
            candidates = tuple(ImageCandidate(label, tuple(box)) for label, box in frame["predictions"])
            view = SemanticObservation("camera", frame["rgb_sha256"], metadata["model"], metadata["revision"],
                                       width, height, candidates)
            head = store.publish_semantics(head.cursor, view)
            for interval, cursor in cursors.items():
                if revision % interval and revision != metadata["images"]:
                    continue
                batch = store.changes_since(cursor)
                gap = revision - cursor.revision
                expected = [] if gap > capacity else list(range(cursor.revision + 1, revision + 1))
                if batch.resnapshot_required != (gap > capacity):
                    raise ValueError("Incorrect history eviction signal")
                if [change.cursor.revision for change in batch.changes] != expected:
                    raise ValueError("Incorrect revision sequence")
                snap = batch.snapshot
                if snap.cursor.revision != revision or snap.semantic_views["camera"] != view:
                    raise ValueError("Recovered snapshot has inconsistent observations")
                if [candidate for _, _, candidate in snap.iter_candidates()] != list(candidates):
                    raise ValueError("Recovered inventory disagrees with saved inference")
                cursors[interval] = snap.cursor
                stats = report[interval]
                stats["reads"] += 1
                stats["resnapshots"] += int(batch.resnapshot_required)
                stats["changes_received"] += len(batch.changes)
    if head.cursor.revision != metadata["images"] or head.cursor.revision != 128:
        raise ValueError("Incomplete input sequence")
    return dict(frames=head.cursor.revision, history_capacity=capacity, by_read_interval=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.archive, args.receipts), indent=2))
