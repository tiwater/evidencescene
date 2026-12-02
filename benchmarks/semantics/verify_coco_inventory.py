"""Rebuild category and box scores from the public archive and saved predictions."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import yaml

from bench_coco_inventory import reference_boxes, score


def verify(archive, config, journal, summary):
    result = json.loads(summary.read_bytes())
    for path, key in ((archive, "archive_sha256"), (config, "class_config_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != result[key]:
            raise ValueError(f"Dataset input mismatch: {path.name}")
    names = yaml.safe_load(config.read_bytes())["names"]
    classes = set(names.values())
    totals = Counter()
    disabled = Counter()
    per_category = {label: {"annotated_images": 0, "returned_images": 0, "supported_answers": 0}
                    for label in names.values()}
    with ZipFile(archive) as data, gzip.open(journal, "rt") as stream:
        members = set(data.namelist())
        images = sorted(p for p in members if p.startswith("coco128/images/train2017/") and p.endswith(".jpg"))
        if not len(images) == result["images"] == 128:
            raise ValueError("Incomplete COCO128 split")
        for path, line in zip(images, stream, strict=True):
            row = json.loads(line)
            image = data.read(path)
            label_path = path.replace("/images/", "/labels/")[:-4] + ".txt"
            labels = data.read(label_path) if label_path in members else b""
            if (row["image"] != path or hashlib.sha256(image).hexdigest() != row["rgb_sha256"]
                    or hashlib.sha256(labels).hexdigest() != row["label_sha256"]
                    or (label_path in members) != row["label_file_present"]):
                raise ValueError(f"Image or annotation digest mismatch at {path}")
            truth = reference_boxes(labels.decode(), names, Image.open(io.BytesIO(image)).size)
            candidates = row["predictions"]
            present = {name for name, _ in candidates}
            counts = score(candidates, truth, classes, {n: n in present for n in classes})
            if dict(counts) != row["counts"]:
                raise ValueError(f"Recorded counts differ at {path}")
            annotated = {name for name, _ in truth}
            for name, entry in per_category.items():
                entry["annotated_images"] += name in annotated
                entry["returned_images"] += name in present
                entry["supported_answers"] += name in annotated and name in present
            totals.update(counts)
            disabled.update(score([], truth, classes, {}))
    if dict(totals) != result["counts"]["enabled"] or dict(disabled) != result["counts"]["disabled"]:
        raise ValueError("Aggregate counts differ")
    annotated_categories = [c for c in per_category.values() if c["annotated_images"]]
    return {
        "images": len(images),
        "annotated_categories": len(annotated_categories),
        "categories_with_supported_answers": sum(c["supported_answers"] > 0 for c in annotated_categories),
        "macro_image_category_recall": sum(c["supported_answers"] / c["annotated_images"]
                                            for c in annotated_categories) / len(annotated_categories),
        "categories": per_category,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "config", "journal", "summary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--by-category", type=Path, help="Write category-level counts and macro recall")
    args = parser.parse_args()
    report = verify(args.archive, args.config, args.journal, args.summary)
    if args.by_category:
        args.by_category.write_text(json.dumps(report, indent=2) + "\n")
    print("Verified all 128 images, annotation digests, per-image scores and both aggregate policies.")
