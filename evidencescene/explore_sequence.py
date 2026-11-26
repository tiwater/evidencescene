"""Publish RGB observations from a JSON Lines manifest into one scene and query each revision."""
import argparse
from dataclasses import asdict
import io
import json
from pathlib import Path

from PIL import Image

from evidencescene.spatial_state import RevisionConflict, SceneStore
from evidencescene.explore_rgb import detect_view, ground_matches, load_florence, load_sam_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--cpu-precision", choices=("float32", "bfloat16"), default="float32",
                        help="CPU precision for Florence inference")
    parser.add_argument("--category")
    parser.add_argument("--locate", help="Find regions proposed for this phrase in each frame")
    parser.add_argument("--scene-caption", action="store_true", help="Describe each full camera view with Florence")
    parser.add_argument("--include-history", action="store_true", help="Include matching regions from superseded views")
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
                               sensor_clock=record.get("sensor_clock_id"), observation_ns=record.get("observation_ns"),
                               scene_caption=args.scene_caption, locate=args.locate, cpu_precision=args.cpu_precision)
            try:
                snapshot = store.publish_semantics(store.snapshot().cursor, view)
            except RevisionConflict as exc:
                print(json.dumps({"cursor": asdict(exc.cursor), "status": "rejected",
                                  "source_id": view.source_id, "observation_id": view.observation_id,
                                  "reason": str(exc)}), flush=True)
                continue
            if depth_npz is not None:
                indices = [i for source, i, _ in snapshot.iter_candidates(args.category, query_phrase=args.locate)
                           if source.source_id == view.source_id]
                if indices and predictor is None:
                    predictor = load_sam_predictor()
                snapshot = ground_matches(
                    store, snapshot, view, image, indices=indices, predictor=predictor,
                    depth_npz=args.manifest.parent / depth_npz, camera_path=args.manifest.parent / camera_path,
                    camera_frame=record.get("camera_frame", f"{view.source_id}_optical"),
                )
                view = snapshot.semantic_views[view.source_id]
            matches = [{"source_id": source.source_id, "observation_id": source.observation_id,
                        "candidate_index": index, "candidate": asdict(candidate)}
                       for source, index, candidate in snapshot.iter_candidates(args.category, query_phrase=args.locate)]
            result = {"cursor": asdict(snapshot.cursor), "status": "published", "observation": asdict(view),
                      "matches": matches}
            if args.locate is not None:
                result["query_phrase"] = args.locate
            if args.include_history:
                result["past_matches"] = [
                    {"last_current_cursor": asdict(past.last_current_cursor), "source_id": past.observation.source_id,
                     "observation_id": past.observation.observation_id, "sensor_clock_id": past.observation.sensor_clock_id,
                     "observation_ns": past.observation.observation_ns, "candidate_index": index,
                     "candidate": asdict(candidate)}
                    for past, index, candidate in snapshot.past_candidates(args.category)
                    if args.locate is None or candidate.query_phrase == args.locate
                ]
                result["evicted_semantic_views"] = snapshot.evicted_semantic_views
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
