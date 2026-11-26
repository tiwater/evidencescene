"""Publish RGB observations from a JSON Lines manifest into one scene and query each revision."""
import argparse
from dataclasses import asdict
import io
import json
from pathlib import Path

from PIL import Image

from evidencescene.spatial_state import RevisionConflict, SceneStore
from explore_rgb import detect_view, load_florence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--category")
    args = parser.parse_args()
    model, processor = load_florence()
    store = SceneStore("scene")
    with args.manifest.open(encoding="utf-8") as rows:
        for row in rows:
            record = json.loads(row)
            content = (args.manifest.parent / record["image"]).read_bytes()
            image = Image.open(io.BytesIO(content)).convert("RGB")
            view = detect_view(model, processor, image, content, source_id=record["source_id"],
                               sensor_clock=record.get("sensor_clock_id"), observation_ns=record.get("observation_ns"))
            try:
                snapshot = store.publish_semantics(store.snapshot().cursor, view)
            except RevisionConflict as exc:
                print(json.dumps({"cursor": asdict(store.snapshot().cursor), "status": "rejected",
                                  "source_id": view.source_id, "observation_id": view.observation_id,
                                  "reason": str(exc)}), flush=True)
                continue
            matches = [{"source_id": source.source_id, "observation_id": source.observation_id,
                        "candidate_index": index, "candidate": asdict(candidate)}
                       for source, index, candidate in snapshot.iter_candidates(args.category)]
            print(json.dumps({"cursor": asdict(snapshot.cursor), "status": "published", "observation": asdict(view),
                              "matches": matches}), flush=True)


if __name__ == "__main__":
    main()
