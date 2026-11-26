"""Publish RGB observations from a JSON Lines manifest into one scene and query each revision."""
import argparse
from dataclasses import asdict
import io
import json
from pathlib import Path

from PIL import Image

from evidencescene.spatial_state import RevisionConflict, SceneStore
from explore_rgb import detect_view, ground_matches, load_florence, load_sam_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--category")
    args = parser.parse_args()
    model, processor = load_florence()
    predictor = None
    store = SceneStore("scene")
    with args.manifest.open(encoding="utf-8") as rows:
        for row in rows:
            record = json.loads(row)
            depth_npz = record.get("depth_npz")
            camera_path = record.get("camera")
            if (depth_npz is None) != (camera_path is None):
                raise ValueError("An RGB-D record requires both depth_npz and camera")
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
            if depth_npz is not None:
                indices = [i for source, i, _ in snapshot.iter_candidates(args.category)
                           if source.source_id == view.source_id]
                if indices:
                    if predictor is None:
                        predictor = load_sam_predictor()
                    snapshot = ground_matches(
                        store, snapshot, view, image, indices=indices, predictor=predictor,
                        depth_npz=args.manifest.parent / depth_npz, camera_path=args.manifest.parent / camera_path,
                        camera_frame=record.get("camera_frame", f"{view.source_id}_optical"),
                    )
                    view = snapshot.semantic_views[view.source_id]
            matches = [{"source_id": source.source_id, "observation_id": source.observation_id,
                        "candidate_index": index, "candidate": asdict(candidate)}
                       for source, index, candidate in snapshot.iter_candidates(args.category)]
            print(json.dumps({"cursor": asdict(snapshot.cursor), "status": "published", "observation": asdict(view),
                              "matches": matches}), flush=True)


if __name__ == "__main__":
    main()
