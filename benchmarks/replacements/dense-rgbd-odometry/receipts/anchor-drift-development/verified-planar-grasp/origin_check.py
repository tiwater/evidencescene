"""Cross-check the proposed absolute pose by rendering current measured foreground into the first observation."""

import argparse, gzip, hashlib, json, tarfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import cv2, numpy as np
from scipy.spatial.transform import Rotation
from evidencescene.tracking._grasp_support import target_points


def check(initial, frame, k, initial_from_now):
    points = target_points(frame)
    if points is None:
        return None
    h, w = initial.mask.shape
    d = cv2.distanceTransform(np.uint8(~initial.mask), cv2.DIST_L2, 3)

    def project(xyz):
        uvw = xyz @ k.T
        uv = np.rint(uvw[:, :2] / np.maximum(0.01, uvw[:, 2:])).astype(int)
        x, y = uv.T
        good = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (xyz[:, 2] > 0.01)
        return x.clip(0, w - 1), y.clip(0, h - 1), good

    xx, yy, _ = project(points)
    colors = frame.rgb[yy, xx].astype(float)
    x0, y0, bw, bh = cv2.boundingRect(np.uint8(initial.mask))
    if not bw:
        return None

    def verify(xyz):
        p = xyz @ initial_from_now[:3, :3].T + initial_from_now[:3, 3]
        x, y, inside = project(p)
        overlap = inside & (d[y, x] <= 2.0)
        observed = initial.depth_mm[y, x] * 0.001
        near = overlap & (observed > 0) & (abs(observed - p[:, 2]) < 0.025)
        free = inside & (~overlap) & (observed > 0) & (p[:, 2] < observed + 0.01)
        rgb = np.max(abs(initial.rgb[y, x].astype(float) - colors), axis=1) < 45
        geom = float(overlap.mean())
        photo = float((overlap & rgb).mean())
        conflict = float(free.mean())
        cells = np.column_stack(
            (
                np.minimum(3, np.maximum(0, (x - x0) * 4 // bw)),
                np.minimum(3, np.maximum(0, (y - y0) * 4 // bh)),
            )
        )
        coverage = len(np.unique(cells[near & rgb], axis=0))
        return dict(
            overlap=geom,
            photo=photo,
            conflict=conflict,
            measured_cells=coverage,
            matched_depth=int(near.sum()),
            score=geom + photo - conflict,
        )

    selected = verify(points)
    if (
        selected["overlap"] < 0.50
        or selected["photo"] < 0.25
        or selected["conflict"] > 0.20
        or selected["measured_cells"] < 3
    ):
        return dict(absolute=False, **selected)
    center = np.median(points, axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    rival = max(
        verify(
            (points - center) @ Rotation.from_rotvec(a * angle).as_matrix().T + center
        )["score"]
        for a in axes
        for angle in (-np.pi / 2, np.pi / 2, np.pi)
    )
    return dict(absolute=True, rival_margin=selected["score"] - rival, **selected)


def evaluate(data, paired, path, *, translation=False):
    rows = json.loads(path.read_text())
    tags = {(r["subject"], r["session"], r["camera"], r["target"]): r for r in rows}
    scores = json.loads((paired / "rows.json").read_text())
    with tarfile.open(paired / "paired-tracks.tar.gz") as tar:
        for r in scores:
            key = tuple(r[k] for k in ("subject", "session", "camera", "target"))
            sub, act, cam, obj = key
            row = tags.pop(key)
            if not any(v["proposal"] is not None for v in row["gaps"]):
                continue
            blob = tar.extractfile(
                f"results/candidate/{sub}--{act}--{cam}/{obj}.json.gz"
            ).read()
            if hashlib.sha256(blob).hexdigest() != r["trajectory_sha256"]["sdk-cuda"]:
                raise ValueError(obj)
            first = json.loads(gzip.decompress(blob))["poses"][0]
            with ZipFile(next((data / "inputs").glob(act + "-" + cam + "-*.zip"))) as z:
                k = np.array(json.loads(z.read("camera.json"))["intrinsics"])

                def make(i):
                    def decode(tag, ext):
                        return cv2.imdecode(
                            np.frombuffer(z.read(f"{tag}/{i:06d}.{ext}"), np.uint8), -1
                        )

                    return SimpleNamespace(
                        mask=decode("seg", "png") == obj,
                        depth_mm=decode("depth", "png"),
                        rgb=decode("rgb", "jpg"),
                        intrinsics=k,
                    )

                init = make(0)
                for gap in row["gaps"]:
                    if gap["proposal"] is None:
                        continue
                    if translation:
                        from gpu_translation import refine

                        live = make(gap["frame"])
                        if first is None:
                            gap["proposal"] = None
                            continue
                        source = np.asarray(first)
                        motion = np.asarray(gap["proposal"]) @ np.linalg.inv(source)
                        result = refine(init, live, k, motion)
                        if result is not None:
                            corrected, info = result
                            v = check(init, live, k, np.linalg.inv(corrected))
                            gap["translation_search"] = info
                            if v is not None and v["absolute"]:
                                gap["origin_check"] = v
                                gap["proposal"] = (corrected @ source).tolist()
                        continue
                    v = (
                        check(
                            init,
                            make(gap["frame"]),
                            k,
                            np.asarray(first) @ np.linalg.inv(gap["proposal"]),
                        )
                        if first is not None
                        else None
                    )
                    gap["origin_check"] = v
                    if v is None or not v["absolute"]:
                        gap["proposal"] = None
    if tags:
        raise ValueError("incomplete roster")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "paired", "poses", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--refine", action="store_true")
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.data, a.paired, a.poses, translation=a.refine), indent=2)
        + "\n"
    )
