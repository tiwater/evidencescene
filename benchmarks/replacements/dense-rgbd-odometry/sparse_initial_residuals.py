"""Measure 3D agreement for the first pair after sparse-view initialization."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from evidencescene.tracking._multiview_registration import (
    LandmarkViews,
    supported_depth,
    transform,
    lift,
)


def truth(folder, n, name):
    objs = json.loads((folder / f"{n:06d}.json").read_text())["objects"]
    for obj in objs:
        if obj["class"] == name:
            m = np.array(obj["pose_transform_permuted"]).T.copy()
            m[:3, :3] = m[:3, :3] @ [[0, 0, 1], [1, 0, 0], [0, -1, 0]]
            u, _, v = np.linalg.svd(m[:3, :3])
            m[:3, :3] = u @ np.diag([1.0, 1.0, np.linalg.det(u @ v)]) @ v
            m[:3, 3] /= 100
            return m


def measure(work):
    rows = []
    for root in sorted(work.glob("*/data/inputs/*")):
        g = root.name
        k0 = json.loads((root / "_camera_settings.json").read_text())[
            "camera_settings"
        ][0]["intrinsic_settings"]
        k = np.array(
            [[k0["fx"], k0.get("s", 0), k0["cx"]], [0, k0["fy"], k0["cy"]], [0, 0, 1.0]]
        )

        def read(i, obj):
            stem = f"{i:06d}"
            gray = cv2.cvtColor(
                np.asarray(Image.open(root / (stem + ".jpg"))), cv2.COLOR_RGB2GRAY
            )
            z = (
                np.rint(
                    np.asarray(Image.open(root / (stem + ".depth.png")), float) / 10
                )
                * 0.001
            )
            m = np.asarray(Image.open(root / (stem + ".seg.png"))) == obj
            m, z = supported_depth(m, z)
            return gray, m, z

        for obj in json.loads((root / "_object_settings.json").read_text())[
            "exported_objects"
        ]:
            name, id = obj["class"], obj["segmentation_class_id"]
            p0, p1 = [truth(root.parents[1] / "truth" / g, n, name) for n in (0, 1)]
            if p0 is None or p1 is None:
                continue
            a, b = read(0, id), read(1, id)
            tracker = LandmarkViews()
            v = tracker.make_view(*a, k, np.eye(4))
            if v is None:
                continue
            # Offline scorer uses the annotated motion solely to measure 3D residuals
            # on features returned by ordinary identity-seeded optical flow.
            src, uv, z = tracker.matches(v, np.eye(4), *b, k)
            gt = p1 @ np.linalg.inv(p0)
            projected = transform(src, gt)
            errors = np.linalg.norm(projected - lift(uv, z, k), axis=1) * 1000
            rows.append(
                dict(
                    group=g,
                    target=name,
                    source_points=len(v.landmarks),
                    pair_matches=len(src),
                    within_9mm=int((errors <= 9).sum()),
                    median_error_mm=float(np.median(errors)) if len(errors) else None,
                    median_source_mm=float(np.median(v.landmarks[:, 2]) * 1000),
                    target_depth_at_tracked_mm=float(np.median(z) * 1000)
                    if len(z)
                    else None,
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "work", type=Path, help="root of the prepared scene directories"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(measure(args.work), indent=2, allow_nan=False) + "\n"
    )
