"""Explore one RGB image with a locally cached Florence-2 checkpoint."""
import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from evidencescene.spatial_state import ImageCandidate, SceneStore, SemanticObservation


MODEL = "microsoft/Florence-2-base-ft"
REVISION = "f6c1a25888ffc1d945ee8a1a77ac833c7303d46e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--category", help="Filter detections by exact case-insensitive label")
    args = parser.parse_args()
    content = args.image.read_bytes()
    image = Image.open(io.BytesIO(content)).convert("RGB")
    options = dict(revision=REVISION, local_files_only=True, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(MODEL, **options)
    model = AutoModelForCausalLM.from_pretrained(MODEL, **options).eval()
    task = "<OD>"
    inputs = processor(text=task, images=image, return_tensors="pt")
    with torch.inference_mode():
        tokens = model.generate(**inputs, max_new_tokens=512, do_sample=False, num_beams=3)
    text = processor.batch_decode(tokens, skip_special_tokens=False)[0]
    result = processor.post_process_generation(text, task=task, image_size=image.size)[task]
    candidates = tuple(ImageCandidate(label, tuple(box)) for label, box in
                       zip(result["labels"], result["bboxes"], strict=True))
    observation = SemanticObservation("rgb", hashlib.sha256(content).hexdigest(), MODEL, REVISION,
                                      image.width, image.height, candidates)
    store = SceneStore("scene")
    snapshot = store.publish_semantics(store.snapshot().cursor, observation)
    print(json.dumps({"cursor": asdict(snapshot.cursor), "observation": asdict(observation),
                      "matches": [asdict(c) for _, c in snapshot.find_candidates(args.category)]}, indent=2))


if __name__ == "__main__":
    main()
