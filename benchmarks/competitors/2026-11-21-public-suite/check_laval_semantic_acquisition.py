"""Measure a conditional RGB query on fixed Laval frames against recorded owner masks."""
import argparse
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
from tempfile import NamedTemporaryFile, TemporaryFile
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from explore_rgb import MODEL, REVISION, detect_view, generate_for_image, load_florence
from evidencescene.spatial_state import ImageCandidate, SceneStore


def measure(action, phrase, frames, stream):
    if not phrase.strip():
        raise ValueError("Expected a nonempty target phrase")
    records = json.loads((action / "sam-owner/results.json").read_bytes())["records"]
    if frames is None:
        frames = range(len(records))
    elif len(set(frames)) != len(frames) or any(i < 0 or i >= len(records) for i in frames):
        raise ValueError("Expected distinct frame indices within the action")
    if not frames:
        raise ValueError("Expected at least one frame")
    localized = dict.fromkeys(("disabled", "passive", "conditional"), 0)
    phrase_requests = 0
    enabled = SceneStore("rgb")
    disabled = SceneStore("rgb")
    first_queryable_s = None
    start = perf_counter()
    sequence_start = start
    model, processor = load_florence()
    load_s = perf_counter() - start
    for i in frames:
        frame_start = perf_counter()
        content = (action / "sample" / f"{i}.png").read_bytes()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        start = perf_counter()
        detected = detect_view(model, processor, image, content, source_id=action.name)
        snapshot = enabled.publish_semantics(enabled.snapshot().cursor, detected)
        passive = tuple(c for _, _, c in snapshot.iter_candidates(phrase))
        if first_queryable_s is None:
            first_queryable_s = perf_counter() - sequence_start
        passive_ms = 1000 * (perf_counter() - start)
        active = passive
        extra_ms = 0.
        if len(passive) != 1:
            start = perf_counter()
            task = "<CAPTION_TO_PHRASE_GROUNDING>"
            pred = generate_for_image(model, processor, image, {task: phrase})[task]
            active = tuple(ImageCandidate(label, tuple(box), query_phrase=phrase)
                           for label, box in zip(pred["labels"], pred["bboxes"], strict=True))
            updated = replace(detected, candidates=detected.candidates + active)
            snapshot = enabled.publish_semantics(snapshot.cursor, updated)
            active = tuple(c for _, _, c in snapshot.iter_candidates(query_phrase=phrase))
            extra_ms = 1000 * (perf_counter() - start)

        update_ms = 1000 * (perf_counter() - frame_start)
        unknown = tuple(c for _, _, c in disabled.snapshot().iter_candidates(phrase))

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

        inventory = score(detected.candidates)
        assignment = detected.match_owner_mask(mask, mask_id=digest, minimum_iou=.5, minimum_margin=0)
        owner_label = (None if assignment.candidate_index is None else
                       detected.candidates[assignment.candidate_index].label)
        row = {"frame": i, "rgb_sha256": detected.observation_id, "mask_sha256": digest,
                     "disabled": score(unknown), "inventory": inventory["candidates"],
                     "owner_label": owner_label, "owner_label_iou": assignment.best_iou,
                     "update_ms": update_ms, "passive": score(passive), "conditional": score(active), "detection_ms": passive_ms,
                     "requested_phrase": len(passive) != 1, "extra_query_ms": extra_ms}
        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        for policy in localized:
            localized[policy] += row[policy]["localized"]
        phrase_requests += row["requested_phrase"]
    return {"first_queryable_s": first_queryable_s, "action": action.name, "query": phrase, "model": MODEL, "model_revision": REVISION,
            "load_s": load_s, "peak_rss_KiB_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "denominator": len(frames), "phrase_requests": phrase_requests, "localized": localized}


def write_receipt(output, summary, stream):
    """Publish a complete JSON receipt without loading the journal back into RAM."""
    stream.seek(0)
    target = NamedTemporaryFile(mode="w", dir=output.parent, delete=False, encoding="utf-8")
    temporary = Path(target.name)
    try:
        with target:
            target.write('{"rows":[')
            count = 0
            for line in stream:
                if count:
                    target.write(",")
                target.write(line)
                count += 1
            if count != summary["denominator"]:
                raise ValueError("Journal length differs from measured frame count")
            target.write("]")
            for key, value in summary.items():
                target.write("," + json.dumps(key) + ":" + json.dumps(value, allow_nan=False))
            target.write("}\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phrase", required=True)
    parser.add_argument("--frames", type=int, nargs="+", help="Default: all frames in source order")
    parser.add_argument("--journal", type=Path, help="Write each scored frame to a new JSONL file")
    args = parser.parse_args()
    if args.journal and args.journal.resolve() == args.output.resolve():
        parser.error("The journal and final receipt require separate paths")
    with (args.journal.open("x+", encoding="utf-8") if args.journal else
          TemporaryFile(mode="w+", dir=args.output.parent, encoding="utf-8")) as stream:
        summary = measure(args.action, args.phrase.strip(), args.frames, stream)
        write_receipt(args.output, summary, stream)
