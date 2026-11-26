"""Measure a conditional RGB query on fixed Laval frames against recorded owner masks."""
import argparse
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from explore_rgb import MODEL, REVISION, detect_view, generate_for_image, load_florence
from evidencescene.spatial_state import ImageCandidate


def measure(action, phrase, frames):
    if not phrase.strip():
        raise ValueError("Expected a nonempty target phrase")
    records = json.loads((action / "sam-owner/results.json").read_bytes())["records"]
    if not frames or len(set(frames)) != len(frames) or any(i < 0 or i >= len(records) for i in frames):
        raise ValueError("Expected distinct frame indices within the action")
    rows = []
    start = perf_counter()
    model, processor = load_florence()
    load_s = perf_counter() - start
    for i in frames:
        content = (action / "sample" / f"{i}.png").read_bytes()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        start = perf_counter()
        detected = detect_view(model, processor, image, content, source_id=action.name)
        passive = tuple(c for c in detected.candidates if c.label.casefold() == phrase.casefold())
        passive_ms = 1000 * (perf_counter() - start)
        active = passive
        extra_ms = 0.
        if len(passive) != 1:
            start = perf_counter()
            task = "<CAPTION_TO_PHRASE_GROUNDING>"
            pred = generate_for_image(model, processor, image, {task: phrase})[task]
            active = tuple(ImageCandidate(label, tuple(box), query_phrase=phrase)
                           for label, box in zip(pred["labels"], pred["bboxes"], strict=True))
            extra_ms = 1000 * (perf_counter() - start)

        # Reference pixels become available to the scorer only after the action is chosen.
        record = records[i]
        if record["index"] != i or record["status"] != "available":
            raise ValueError(f"Missing reference for frame {i}")
        mask_bytes = (action / "sam-owner" / record["mask_artifact"]).read_bytes()
        digest = hashlib.sha256(mask_bytes).hexdigest()
        if digest != record["mask_sha256"]:
            raise ValueError(f"Reference digest mismatch for frame {i}")
        with np.load(io.BytesIO(mask_bytes), allow_pickle=False) as ref:
            mask = ref["mask"].astype(bool)

        def score(candidates):
            view = replace(detected, candidates=candidates)
            match = view.match_owner_mask(mask, mask_id=digest, minimum_iou=.5, minimum_margin=0)
            return {"candidates": [asdict(c) for c in candidates], "best_iou": match.best_iou,
                    "localized": len(candidates) == 1 and match.candidate_index is not None}

        rows.append({"frame": i, "rgb_sha256": detected.observation_id, "mask_sha256": digest,
                     "passive": score(passive), "conditional": score(active), "detection_ms": passive_ms,
                     "requested_phrase": len(passive) != 1, "extra_query_ms": extra_ms})
    return {"action": action.name, "query": phrase, "model": MODEL, "model_revision": REVISION,
            "load_s": load_s, "peak_rss_KiB_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "rows": rows, "denominator": len(rows), "phrase_requests": sum(r["requested_phrase"] for r in rows),
            "localized": {key: sum(r[key]["localized"] for r in rows) for key in ("passive", "conditional")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phrase", required=True)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    args = parser.parse_args()
    result = measure(args.action, args.phrase.strip(), args.frames)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
