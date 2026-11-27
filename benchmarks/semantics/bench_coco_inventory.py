"""Score scene category queries and class-aware box coverage on all COCO128 images."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from evidencescene.spatial_state import SceneStore


def reference_boxes(labels, names, size):
    result = []
    for line in labels.splitlines():
        if not line.strip():
            continue
        category, x, y, w, h = line.split()
        x, y, w, h = map(float, (x, y, w, h))
        width, height = size
        result.append((names[int(category)], [(x-w/2)*width, (y-h/2)*height,
                                               (x+w/2)*width, (y+h/2)*height]))
    return result


def overlap(left, right):
    x, y = np.maximum(left[:2], right[:2])
    xmax, ymax = np.minimum(left[2:], right[2:])
    area = max(0., xmax-x) * max(0., ymax-y)
    union = (left[2]-left[0])*(left[3]-left[1]) + (right[2]-right[0])*(right[3]-right[1]) - area
    return float(area/union) if union > 0 else 0.


def score(boxes, reference, classes, matches):
    present = {name for name, _ in reference}
    proposed = {name for name, _ in boxes}
    valid = {name for name, refs in matches.items() if refs}
    if valid != proposed.intersection(classes):
        raise ValueError("Category query disagrees with the published inventory")
    counts = Counter(present_categories=len(present), returned_categories=len(valid),
                     correctly_returned_categories=len(present & valid), queries=len(classes),
                     reference_boxes=len(reference), predictions_in_vocabulary=sum(n in classes for n, _ in boxes),
                     predictions_outside_vocabulary=sum(n not in classes for n, _ in boxes))
    edges = np.zeros((len(reference), len(boxes)), dtype=bool)
    for i, (label, target) in enumerate(reference):
        for j, (name, box) in enumerate(boxes):
            if name == label:
                edges[i, j] = overlap(box, target) >= .5
    counts["matched_boxes"] = (int(np.count_nonzero(maximum_bipartite_matching(
        csr_matrix(edges), perm_type="column") >= 0)) if edges.size else 0)
    return counts


def run(archive, config, journal, precision="float32", device="cpu"):
    import torch
    from evidencescene.explore_rgb import MODEL, REVISION, detect_view, load_florence

    names = yaml.safe_load(config.read_bytes())["names"]
    if set(names) != set(range(80)):
        raise ValueError("Expected the 80 COCO class IDs")
    vocabulary = set(names.values())
    enabled = SceneStore("coco-image")
    disabled = SceneStore("coco-image")
    started = perf_counter()
    model, processor = load_florence()
    hardware = dict(device=device, torch_version=str(torch.__version__), threads=torch.get_num_threads())
    if device == "cuda":
        if precision != "float32":
            raise ValueError("The CUDA comparison uses FP32")
        torch.cuda.reset_peak_memory_stats()
        model.to(device)
        torch.cuda.synchronize()
        hardware["gpu"] = torch.cuda.get_device_name()
    load_s = perf_counter()-started
    totals = {mode: Counter() for mode in ("enabled", "disabled")}
    elapsed_ms = []
    with ZipFile(archive) as data, journal.open("x") as stream:
        members = set(data.namelist())
        images = sorted(name for name in members if name.startswith("coco128/images/train2017/")
                        and name.endswith(".jpg"))
        if len(images) != 128:
            raise ValueError("Expected the complete COCO128 image set")
        for number, path in enumerate(images):
            frame_start = perf_counter()
            rgb = data.read(path)
            image = Image.open(io.BytesIO(rgb)).convert("RGB")
            view = detect_view(model, processor, image, rgb, source_id="current-image", cpu_precision=precision)
            snap = enabled.publish_semantics(enabled.snapshot().cursor, view)
            queries = {name: tuple(snap.iter_candidates(name)) for name in vocabulary}
            if device == "cuda":
                torch.cuda.synchronize()
            update_ms = 1000 * (perf_counter()-frame_start)
            if number == 0:
                first_queryable_s = perf_counter()-started
            boxes = [(c.label.casefold(), list(c.bbox_xyxy)) for _, _, c in snap.iter_candidates()]
            label_path = path.replace("/images/", "/labels/")[:-4] + ".txt"
            labels = data.read(label_path) if label_path in members else b""
            truth = reference_boxes(labels.decode(), names, image.size)
            result = score(boxes, truth, vocabulary, queries)
            empty = {name: tuple(disabled.snapshot().iter_candidates(name)) for name in vocabulary}
            baseline = score([], truth, vocabulary, empty)
            totals["enabled"].update(result)
            totals["disabled"].update(baseline)
            elapsed_ms.append(update_ms)
            row = dict(image=path, rgb_sha256=view.observation_id, label_sha256=hashlib.sha256(labels).hexdigest(),
                       label_file_present=label_path in members, predictions=boxes, counts=result, update_ms=update_ms)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    if device == "cuda":
        hardware.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return dict(**hardware, model=MODEL, revision=REVISION, cpu_precision=precision if device == "cpu" else None, images=len(images), counts=totals,
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                class_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                load_s=load_s, first_queryable_s=first_queryable_s,
                update_p50_ms=float(np.percentile(elapsed_ms, 50)), update_p95_ms=float(np.percentile(elapsed_ms, 95)),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("journal", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--cpu-precision", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    results = run(args.archive, args.config, args.journal, args.cpu_precision, args.device)
    args.summary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
