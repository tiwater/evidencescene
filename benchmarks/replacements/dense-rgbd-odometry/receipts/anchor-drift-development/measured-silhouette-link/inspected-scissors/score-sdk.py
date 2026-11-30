"""Recompute this comparison from archived trajectories, YCB-M annotations and mesh."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3]))
from audit_development_poses import independent_score
from score_dex_pair import polar_so3


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("annotations", type=Path, help="directory of numbered frame annotation JSON files")
    args.add_argument("model_archive", type=Path, help="YCB-M ycb_models_aligned_cm.tar.gz")
    options = args.parse_args()
    expected = json.loads((here / "inspected-scores.json").read_text())
    native = json.loads(gzip.decompress((here / "native.json.gz").read_bytes()))
    target = native["object"]
    with tarfile.open(options.model_archive) as models:
        data = models.extractfile(f"ycb_models_aligned_cm/{target}/google_16k/textured.obj").read()
    vertices = np.array([line.split()[1:4] for line in data.splitlines() if line.startswith(b"v ")], dtype=float) / 100
    references = []
    for i in range(native["frames"]):
        labels = json.loads((options.annotations / f"{i:06d}.json").read_text())["objects"]
        poses = [label["pose_transform_permuted"] for label in labels if label["class"] == target]
        if len(poses) > 1:
            raise ValueError(f"ambiguous reference for {target}, frame {i}")
        if not poses:
            references.append(None)
            continue
        reference = np.asarray(poses[0], dtype=float).T.copy()
        reference[:3, :3] = reference[:3, :3] @ [[0, 0, 1], [1, 0, 0], [0, -1, 0]]
        reference[:3, 3] /= 100
        references.append(polar_so3(reference))
    for name, recorded in expected.items():
        filename = "silhouette-only-probe" if name == "silhouette_only_diagnostic" else name
        raw = (here / (filename + ".json.gz")).read_bytes()
        if "raw_sha256" in recorded and hashlib.sha256(raw).hexdigest() != recorded["raw_sha256"]:
            raise ValueError(f"trajectory digest differs for {name}")
        poses = json.loads(gzip.decompress(raw))["poses"]
        if len(poses) != len(references):
            raise ValueError(f"trajectory length differs for {name}")
        scores = independent_score(poses, references, vertices)
        if any(scores[k] != recorded[k] for k in ("denominator", "published", "over90")) or not np.isclose(
            scores["auc"], recorded["auc"], rtol=0, atol=1e-10
        ):
            raise ValueError(f"score differs for {name}, recomputed {scores}")
        print(name, json.dumps(scores))


if __name__ == "__main__":
    main()
