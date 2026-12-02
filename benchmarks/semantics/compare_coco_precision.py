"""Compare exact-category answers on matched images from two verified COCO128 runs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import yaml


def compare(dataset, config, first, second):
    names = yaml.safe_load(config.read_bytes())["names"]
    vocabulary = set(names.values())
    counts = Counter()
    by_class = {}
    with ZipFile(dataset) as data, gzip.open(first, "rt") as left, gzip.open(second, "rt") as right:
        members = set(data.namelist())
        images = sorted(n for n in members if n.startswith("coco128/images/train2017/") and n.endswith(".jpg"))
        if len(images) != 128:
            raise ValueError("Expected complete 128-image split")
        for image, a, b in zip(images, left, right, strict=True):
            base, candidate = json.loads(a), json.loads(b)
            label_path = image.replace("/images/", "/labels/")[:-4] + ".txt"
            labels = data.read(label_path) if label_path in members else b""
            image_digest = hashlib.sha256(data.read(image)).hexdigest()
            label_digest = hashlib.sha256(labels).hexdigest()
            for row in (base, candidate):
                if (row["image"] != image or row["rgb_sha256"] != image_digest
                        or row["label_sha256"] != label_digest):
                    raise ValueError(f"Input mismatch for {image}")
            reference = {names[int(line.split()[0])] for line in labels.splitlines()}
            old, new = ({label for label, _ in row["predictions"]} & vocabulary for row in (base, candidate))
            counts["images_with_changed_category_set"] += old != new
            for cls in old ^ new:
                group = ("supported" if cls in reference else "unsupported") + ("_added" if cls in new else "_removed")
                counts[group] += 1
                by_class.setdefault(cls, Counter())[group] += 1
    return dict(images=len(images), queries=len(images)*len(vocabulary), changes=counts, by_class=by_class,
                input_sha256={label:hashlib.sha256(path.read_bytes()).hexdigest()
                              for label,path in (("dataset",dataset),("config",config),("fp32",first),("bf16",second))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "config", "fp32", "bf16", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.dataset, args.config, args.fp32, args.bf16)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
