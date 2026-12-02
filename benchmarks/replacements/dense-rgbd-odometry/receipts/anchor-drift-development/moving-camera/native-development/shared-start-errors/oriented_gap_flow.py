"""Recover metric foreground motion with rotationally normalized image-plane matches."""

from contextlib import ExitStack
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from evidencescene.tracking._context_rgbd_flow import WEIGHTS_SHA256, crop, load_model
from evidencescene.tracking._exterior_range_flow import _dense_pair, _sample
from evidencescene.tracking._reciprocal_foreground_pose import (
    ForegroundCrop,
    ForegroundSource,
)
from shared_material_reach import consistent, fit_motion
from first_view_descriptors import apply, rotation_distance
import evaluate_descriptor_gaps as ev

ROOT = ev.PC / "oriented-gap-flow"
ARMS = ("one-angle", "confirmed")


def axis(mask):
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    values, vec = np.linalg.eigh(np.cov(x, y))
    if values[-1] < 1.25 * max(values[0], 1.0):
        return None
    v = vec[:, -1]
    return math.degrees(math.atan2(v[1], v[0]))


def rotated_points(source, current, target, model, angle):
    rot = cv2.getRotationMatrix2D((111.5, 111.5), angle, 1.0)
    image = cv2.warpAffine(current.image, rot, (224, 224))
    inv = cv2.invertAffineTransform(rot)
    forward, reverse = _dense_pair(source.crop, SimpleNamespace(image=image), model)
    p = source.pixels
    start = p * source.crop.scale + source.crop.origin
    end = start + _sample(forward, start)
    dest = (end @ inv[:, :2].T + inv[:, 2] - current.origin) / current.scale
    back = (end + _sample(reverse, end) - source.crop.origin) / source.crop.scale
    residual = np.linalg.norm(back - p, axis=1)
    x, y = np.rint(dest).astype(int).T
    h, w = target.mask.shape
    keep = (
        (x >= 0)
        & (x < w)
        & (y >= 0)
        & (y < h)
        & np.all((end >= 0) & (end < 223), axis=1)
    )
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    photo = np.abs(source.colors.astype(int) - target.color_rgb[y, x]).max(axis=1)
    ids = np.flatnonzero(keep & target.mask[y, x] & (residual < 1.2) & (photo < 45))
    px, py = p.astype(int).T
    cells = (py // 3) * ((w + 2) // 3) + px // 3
    ids = ids[np.lexsort((photo[ids], residual[ids], cells[ids]))]
    ids = ids[np.unique(cells[ids], return_index=True)[1]]
    return p[ids], dest[ids]


def trace(packet, target, poses, model, previous):
    k = np.array(json.loads(packet.read("camera.json"))["intrinsics"], float)
    ki = np.linalg.inv(k)

    @lru_cache(maxsize=4)
    def frame(i):
        m = ev.decode(packet, f"seg/{i:06d}.png", -1) == target
        return SimpleNamespace(
            color_rgb=cv2.cvtColor(
                ev.decode(packet, f"rgb/{i:06d}.jpg", 1), cv2.COLOR_BGR2RGB
            ),
            depth_mm=ev.decode(packet, f"depth/{i:06d}.png", -1),
            mask=m,
            evidence_hash=str(i),
            axis=axis(m),
        )

    outputs = {a: [] for a in ARMS}
    latest = None
    choices = {e["frame"]: e for e in previous}
    for i, pose in enumerate(poses):
        if pose is not None:
            latest = i
            continue
        base = choices[i]
        rows = {a: dict(frame=i, result="abstain", attempts=[]) for a in ARMS}
        if base["result"] == "supplement":
            for row in rows.values():
                row.update(result="supplement", pose=base["pose"], prior_flow=True)
        elif latest is not None and (region := crop(frame(i))) is not None:
            target_frame = frame(i)
            current = ForegroundCrop(*region)
            for j in dict.fromkeys((latest, 0)):
                if poses[j] is None:
                    continue
                earlier = frame(j)
                src = ForegroundSource.observe(earlier, j, np.asarray(poses[j]))
                if src is None:
                    continue
                angles = [0.0, 90.0, 180.0, 270.0]
                if earlier.axis is not None and target_frame.axis is not None:
                    angles = [
                        target_frame.axis - earlier.axis,
                        target_frame.axis - earlier.axis + 180,
                        *angles,
                    ]
                valid = []
                seen = []
                for a in angles:
                    angle = float(a % 360)
                    if any(abs((angle - v + 180) % 360 - 180) < 1 for v in seen):
                        continue
                    seen.append(angle)
                    p, q = rotated_points(src, current, target_frame, model, angle)
                    rec = dict(source=j, angle=angle, matches=len(p))
                    found = None
                    if len(p) >= 16:
                        sd = consistent(earlier.depth_mm, earlier.mask, p)
                        td = consistent(target_frame.depth_mm, target_frame.mask, q)
                        cv2.setRNGSeed(0)
                        found, checks = fit_motion(p, q, sd, td, k)
                        rec["checks"] = checks
                        if checks != ["supported", "supported"]:
                            found = None
                    for row in rows.values():
                        row["attempts"].append(rec)
                    if found is None:
                        continue
                    z = sd > 0
                    point = np.mean(
                        (np.column_stack((p[z], np.ones(z.sum()))) @ ki.T)
                        * sd[z, None],
                        axis=0,
                    )
                    output = (found @ poses[j]).tolist()
                    if rows["one-angle"]["result"] != "supplement":
                        rows["one-angle"].update(
                            result="supplement", source=j, angles=[angle], pose=output
                        )
                    for aa, old in valid:
                        if (
                            abs((angle - aa + 180) % 360 - 180) >= 20
                            and rotation_distance(old, found) <= 5
                            and np.linalg.norm(apply(old, point) - apply(found, point))
                            <= 0.010
                        ):
                            rows["confirmed"].update(
                                result="supplement",
                                source=j,
                                angles=[aa, angle],
                                pose=(old @ poses[j]).tolist(),
                            )
                            break
                    valid.append((angle, found))
                    if rows["confirmed"]["result"] == "supplement":
                        break
                if rows["confirmed"]["result"] == "supplement":
                    break
        for a, row in rows.items():
            outputs[a].append(row)
    return outputs


def run(cache, weights):
    if ev.digest(weights) != WEIGHTS_SHA256:
        raise ValueError("wrong flow weights")
    cv2.setNumThreads(1)
    model = load_model(weights)
    for group in ("transfer", "grasped", "remaining"):
        original = ev.PC / "flow-gap-depth/measured" / f"{group}-decisions.json.gz"
        prev = {
            r["stream"]: r
            for r in json.loads(gzip.decompress(original.read_bytes()))["tracks"]
        }
        records = {a: [] for a in ARMS}
        with ExitStack() as stack:
            for name, folder, filename, d, _, _, sha in ev.enrollment(
                cache, group, stack
            ):
                path = cache / folder / "inputs" / filename
                if (
                    ev.digest(path) != d["archive_sha256"]
                    or prev[name]["baseline"] != sha
                ):
                    raise ValueError("wrong source")
                with ZipFile(path) as z:
                    events = (
                        trace(
                            z,
                            int(name.split("/")[-1].split(".")[0]),
                            d["poses"],
                            model,
                            prev[name]["events"],
                        )
                        if None in d["poses"]
                        else {a: [] for a in ARMS}
                    )
                for a in ARMS:
                    records[a].append(
                        dict(
                            stream=name,
                            baseline=sha,
                            archive_sha256=d["archive_sha256"],
                            events=events[a],
                        )
                    )
        for a in ARMS:
            dest = ROOT / a
            dest.mkdir(parents=True, exist_ok=True)
            (dest / f"{group}-decisions.json.gz").write_bytes(
                gzip.compress(
                    json.dumps(
                        dict(
                            checkpoint=WEIGHTS_SHA256,
                            prior_sha256=ev.digest(original),
                            source_sha256=ev.digest(Path(__file__)),
                            tracks=records[a],
                        ),
                        allow_nan=False,
                    ).encode(),
                    mtime=0,
                )
            )
        print(group, len(records[ARMS[0]]), flush=True)


if __name__ == "__main__":
    cache = Path(sys.argv[2])
    if sys.argv[1] == "collect":
        run(cache, Path(sys.argv[3]))
    elif sys.argv[1] == "score":
        for a in ARMS:
            ev.OUT = ROOT / a
            for g in ("transfer", "grasped", "remaining"):
                ev.score(cache, g)
    else:
        raise ValueError("unknown stage")
