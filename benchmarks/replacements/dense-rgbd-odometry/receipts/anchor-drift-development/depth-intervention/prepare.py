"""Create labeled development-only interventions on target depth in registered DexYCB clips."""

import argparse
import hashlib
import io
import itertools
import json
import tarfile
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
import yaml
from numba import njit

CASES = [
    (
        "dex-grasp-silhouette-transfer",
        "20200813_154808",
        "836212060125",
        17,
        "037_scissors",
    ),
    (
        "dex-grasp-silhouette-transfer",
        "20200813_154808",
        "932122061900",
        17,
        "037_scissors",
    ),
    (
        "dex-planar-grasp-transfer",
        "20200813_154335",
        "932122062010",
        15,
        "035_power_drill",
    ),
    (
        "dex-grasp-silhouette-transfer",
        "20200709_145837",
        "836212060125",
        11,
        "019_pitcher_base",
    ),
]
VARIANTS = (
    "remove_discrepant",
    "correct_measured",
    "fill_and_correct",
    "fill_missing_only",
    "correct_initial_only",
    "correct_after_initial",
)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def decode_grid(packet, kind, stem):
    return cv2.imdecode(np.frombuffer(packet.read(f"{kind}/{stem}.png"), np.uint8), -1)


def triangles(path):
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append(list(map(float, parts[1:4])))
        elif parts[0] == "f":
            indices = [int(v.split("/")[0]) - 1 for v in parts[1:]]
            if min(indices) < 0:
                raise ValueError("expected positive OBJ vertex indices")
            faces.extend([indices[0], a, b] for a, b in itertools.pairwise(indices))
    return np.array(vertices), np.array(faces, dtype=np.int32)


@njit(cache=True)
def render(points, faces, k, height, width):
    """Rasterize at integer camera pixel centers using perspective-correct depth."""
    depth = np.full((height, width), np.inf)
    z = points[:, 2]
    u = (k[0, 0] * points[:, 0] + k[0, 1] * points[:, 1]) / z + k[0, 2]
    v = k[1, 1] * points[:, 1] / z + k[1, 2]
    for a, b, c in faces:
        if min(z[a], z[b], z[c]) <= 0:
            continue
        ax, ay = u[a], v[a]
        bx, by, cx, cy = u[b] - ax, v[b] - ay, u[c] - ax, v[c] - ay
        det = bx * cy - by * cx
        if abs(det) < 1e-10:
            continue
        x0 = max(0, int(np.ceil(min(ax, u[b], u[c]))))
        x1 = min(width - 1, int(np.floor(max(ax, u[b], u[c]))))
        y0 = max(0, int(np.ceil(min(ay, v[b], v[c]))))
        y1 = min(height - 1, int(np.floor(max(ay, v[b], v[c]))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                w1 = ((x - ax) * cy - (y - ay) * cx) / det
                w2 = (bx * (y - ay) - by * (x - ax)) / det
                if min(w1, w2, 1 - w1 - w2) < -1e-10:
                    continue
                distance = 1 / ((1 - w1 - w2) / z[a] + w1 / z[b] + w2 / z[c])
                depth[y, x] = min(depth[y, x], distance)
    return depth


def check_render():
    # A nearer tilted triangle intersects the central ray at the harmonic mean.
    k = np.eye(3)
    rays = np.array([[0.0, 0.0, 1.0], [4.0, 0.0, 1.0], [0.0, 4.0, 1.0]])
    points = np.vstack((4 * rays, rays * np.array([[1.0], [2.0], [2.0]])))
    faces = np.array([[0, 1, 2], [5, 4, 3]], np.int32)
    depth = render(points, faces, k, 5, 5)
    if (
        not np.isclose(depth[1, 1], 4 / 3)
        or not np.isinf(depth[4, 4])
        or depth[0, 0] != 1
    ):
        raise ValueError("triangle projection or z-buffer check failed")


def prepare(cache, work):
    check_render()
    for folder, session, camera, target, model in CASES:
        src = cache / folder
        entry = next(
            r
            for r in json.loads((src / "plan.json").read_bytes())
            if r["session"] == session and r["camera"] == camera
        )
        if entry["subject"] not in ("20200709-subject-01", "20200813-subject-02"):
            raise ValueError("development recordings only")
        name = f"{session}-{camera}-{target}"
        out = work / name
        out.mkdir(exist_ok=True, parents=True)
        packet = src / "inputs" / entry["filename"]
        original = sha(packet)
        if not packet.stem.endswith(original):
            raise ValueError("observation digest mismatch")
        obj = work / "models" / model / "textured_simple.obj"
        vertices, faces = triangles(obj)
        shard = src / "data" / entry["subject"] / (session + ".tar")
        frame_rows = []
        with ExitStack() as stack:
            z = stack.enter_context(ZipFile(packet))
            tar = stack.enter_context(tarfile.open(shard))
            children = {
                tag: stack.enter_context(ZipFile(out / (tag + ".tmp"), "w"))
                for tag in VARIANTS
            }
            for f in z.namelist():
                if not f.startswith("depth/"):
                    buf = z.read(f)
                    for child in children.values():
                        child.writestr(ZipInfo(f), buf)
            info = json.loads(z.read("camera.json"))
            k = np.array(info["intrinsics"])
            slot = yaml.safe_load(tar.extractfile("meta.yml"))["ycb_ids"].index(target)
            for i in range(info["frames"]):
                stem = f"{i:06d}"

                depth = decode_grid(z, "depth", stem)
                mask = decode_grid(z, "seg", stem) == target
                with np.load(
                    io.BytesIO(tar.extractfile(f"{camera}/labels_{stem}.npz").read()),
                    allow_pickle=False,
                ) as lab:
                    transform = lab["pose_y"][slot]
                if not transform.any():
                    raise ValueError("missing development pose for oracle intervention")
                predicted = render(
                    vertices @ transform[:, :3].T + transform[:, 3],
                    faces,
                    k,
                    *depth.shape,
                )
                geometric = mask & np.isfinite(predicted)
                ref = np.rint(np.where(geometric, predicted, 0) * 1000).astype(
                    np.uint16
                )
                residual = depth.astype(np.int32) - ref.astype(np.int32)
                measurable = geometric & (depth > 0)
                bad = measurable & (abs(residual) > 10)
                missing = geometric & (depth == 0)
                frame_rows.append(
                    {
                        "frame": i,
                        "mask": int(mask.sum()),
                        "rendered_in_mask": int(geometric.sum()),
                        "measured": int(measurable.sum()),
                        "too_near": int((measurable & (residual < -10)).sum()),
                        "too_far": int((measurable & (residual > 10)).sum()),
                        "missing": int(missing.sum()),
                    }
                )
                for tag, child in children.items():
                    changed = depth.copy()
                    if tag == "fill_missing_only":
                        changed[missing] = ref[missing]
                    elif tag == "remove_discrepant":
                        changed[bad] = 0
                    elif (tag != "correct_initial_only" or i == 0) and (
                        tag != "correct_after_initial" or i > 0
                    ):
                        changed[bad] = ref[bad]
                        if tag == "fill_and_correct":
                            changed[missing] = ref[missing]
                    encoded, png = cv2.imencode(".png", changed)
                    if not encoded:
                        raise ValueError("could not encode intervention")
                    child.writestr(ZipInfo(f"depth/{stem}.png"), png.tobytes())
        variants = {}
        for tag in VARIANTS:
            staged = out / (tag + ".tmp")
            value = sha(staged)
            file = out / (tag + "-" + value + ".zip")
            staged.replace(file)
            variants[tag] = file.name
        meta = {
            "session": session,
            "subject": entry["subject"],
            "camera": camera,
            "target": target,
            "folder": folder,
            "original_packet": entry["filename"],
            "original_sha256": original,
            "source_sha256": sha(shard),
            "mesh": model,
            "mesh_sha256": sha(obj),
            "variants": variants,
            "frames": frame_rows,
        }
        (out / "plan.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(name, len(frame_rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    prepare(args.cache, args.work)
