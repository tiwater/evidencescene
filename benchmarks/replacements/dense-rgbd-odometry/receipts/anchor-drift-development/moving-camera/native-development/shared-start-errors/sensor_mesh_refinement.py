"""Evaluate a frozen render-and-compare refiner on meshes built from earlier RGB-D only."""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ARMS = ("refined", "two-views")
UPSTREAM = "a1b694b83e633c2cb6115b9063d940a687759392"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(cache, out):
    from contextlib import ExitStack
    from evaluate_descriptor_gaps import PC, enrollment

    prev_file = PC / "flow-gap-depth/measured/transfer-decisions.json.gz"
    prev = {
        r["stream"]: r
        for r in json.loads(gzip.decompress(prev_file.read_bytes()))["tracks"]
    }
    rows = []
    with ExitStack() as stack:
        for n, folder, file, d, _, _, h in enrollment(cache, "transfer", stack):
            packet = cache / folder / "inputs" / file
            if sha(packet) != d["archive_sha256"] or prev[n]["baseline"] != h:
                raise ValueError("different public input")
            rows.append(
                dict(
                    stream=n,
                    file=str(packet.resolve()),
                    baseline=h,
                    archive_sha256=d["archive_sha256"],
                    poses=d["poses"],
                    filled={
                        str(e["frame"]): e["pose"]
                        for e in prev[n]["events"]
                        if e["result"] == "supplement"
                    },
                )
            )
    out.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))


@dataclass
class Source:
    index: int
    center: object
    mesh: object
    tensors: object
    diameter: float
    pose: object
    points: object
    colors: object


def source(i, pose, rgb, depth, mask, k):
    import cv2
    import numpy as np
    import trimesh
    from Utils import make_mesh_tensors

    # Only measured neighbors within one continuous surface become triangles.
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    stride = max(1, int(np.ceil(np.sqrt(inner.sum() / 3000))))
    y, x = np.nonzero(inner[::stride, ::stride] & (depth[::stride, ::stride] > 0))
    if len(x) < 30:
        return None
    uv = np.c_[x * stride, y * stride]
    z = depth[uv[:, 1], uv[:, 0]]
    points = (np.c_[uv, np.ones(len(x))] @ np.linalg.inv(k).T) * z[:, None]
    grid = np.full(inner[::stride, ::stride].shape, -1, int)
    grid[y, x] = np.arange(len(x))
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    tris = np.vstack(
        (
            np.stack((a, c, b), axis=-1).reshape(-1, 3),
            np.stack((b, c, d), axis=-1).reshape(-1, 3),
        )
    )
    tris = tris[(tris >= 0).all(axis=1)]
    tris = tris[np.ptp(z[tris], axis=1) < 0.012]
    if len(tris) < 32:
        return None
    used = np.unique(tris)
    points = points[used]
    colors = rgb[uv[used, 1], uv[used, 0]]
    pose = np.array(pose)
    center = np.median(points, axis=0)
    local = points - center
    diam = 2 * float(np.linalg.norm(local, axis=1).max())
    if not 0.02 <= diam <= 0.8:
        return None
    mesh = trimesh.Trimesh(
        vertices=local,
        faces=np.searchsorted(used, tris),
        vertex_colors=colors,
        process=False,
    )
    return Source(i, center, mesh, make_mesh_tensors(mesh), diam, pose, local, colors)


def support(s, p, rgb, depth, mask, k):
    import numpy as np

    xyz = s.points @ p[:3, :3].T + p[:3, 3]
    projected = xyz @ k.T
    uv = np.rint(projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)).astype(int)
    h, w = mask.shape
    ok = (
        (xyz[:, 2] > 0.08)
        & (uv[:, 0] >= 0)
        & (uv[:, 1] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] < h)
    )
    x, y = uv[:, 0].clip(0, w - 1), uv[:, 1].clip(0, h - 1)
    good = (
        ok
        & mask[y, x]
        & (np.abs(xyz[:, 2] - depth[y, x]) < 0.015)
        & (np.abs(rgb[y, x].astype(int) - s.colors.astype(int)).mean(axis=1) < 35)
    )
    return float(good.mean()), len(np.unique(np.c_[x[good] // 8, y[good] // 8], axis=0))


def trace(z, target, poses, filled, refiner, ctx):
    import cv2
    import numpy as np
    import torch
    from Utils import depth2xyzmap_batch

    k = np.array(json.loads(z.read("camera.json"))["intrinsics"], dtype=np.float32)

    def read(i):
        def decode(n, mode):
            return cv2.imdecode(np.frombuffer(z.read(n), np.uint8), mode)

        rgb = cv2.cvtColor(decode(f"rgb/{i:06d}.jpg", 1), cv2.COLOR_BGR2RGB)
        depth = decode(f"depth/{i:06d}.png", -1).astype(np.float32) * 0.001
        mask = decode(f"seg/{i:06d}.png", -1) == target
        return rgb, depth, mask

    events = {a: [] for a in ARMS}
    anchors = []
    recent = origin = None
    built = {}
    for i, p in enumerate(poses):
        if p is not None:
            if origin is None:
                origin = i
            recent = i
            anchors.append(i)
            continue
        candidates = []
        edges = []
        if str(i) not in filled and recent is not None:
            rgb, depth, mask = read(i)
            y, x = np.nonzero(mask & (depth > 0.08))
            if len(x) >= 20:
                current = np.median(
                    (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(k).T)
                    * depth[y, x, None],
                    axis=0,
                )
                xyz = depth2xyzmap_batch(
                    torch.as_tensor(depth, device="cuda")[None],
                    torch.as_tensor(k, device="cuda")[None],
                    zfar=np.inf,
                )[0]
                ids = list(
                    dict.fromkeys([recent, anchors[max(0, len(anchors) - 5)], origin])
                )
                built = {j: v for j, v in built.items() if j in ids}
                for j in ids:
                    if j not in built:
                        built[j] = source(j, poses[j], *read(j), k)
                    s = built[j]
                    if s is None:
                        continue
                    seed = np.eye(4, dtype=np.float32)
                    seed[:3, 3] = current
                    tracked, _ = refiner.predict(
                        rgb=rgb,
                        depth=depth,
                        K=k,
                        ob_in_cams=seed[None],
                        xyz_map=xyz,
                        mesh=s.mesh,
                        mesh_tensors=s.tensors,
                        glctx=ctx,
                        mesh_diameter=s.diameter,
                        iteration=3,
                    )
                    m = tracked[0].cpu().numpy().astype(float)
                    if (
                        not np.isfinite(m).all()
                        or abs(np.linalg.det(m[:3, :3]) - 1) > 0.001
                    ):
                        continue
                    val, cells = support(s, m, rgb, depth, mask, k)
                    center = np.eye(4)
                    center[:3, 3] = -s.center
                    absolute = m @ center @ s.pose
                    edges.append(
                        dict(
                            source=j,
                            triangle_count=len(s.mesh.faces),
                            aligned_share=val,
                            cells=cells,
                        )
                    )
                    candidates.append((j, absolute, val, cells))
        for a in ARMS:
            row = dict(frame=i, result="abstain", sources=edges)
            if str(i) in filled:
                row.update(result="supplement", pose=filled[str(i)], prior_flow=True)
            elif candidates:
                j, p, val, cells = max(candidates, key=lambda t: t[2])
                for t, alt, v, spread in candidates:
                    relative = alt @ np.linalg.inv(p)
                    ang = np.degrees(
                        np.arccos(
                            np.clip((np.trace(relative[:3, :3]) - 1) * 0.5, -1, 1)
                        )
                    )
                    diff = np.linalg.norm(
                        relative[:3, :3] @ current + relative[:3, 3] - current
                    )
                    if a == "refined" or (
                        abs(t - j) >= 3
                        and min(val, v) >= 0.5
                        and min(cells, spread) >= 4
                        and ang < 8
                        and diff < 0.012
                    ):
                        row.update(
                            result="supplement",
                            pose=p.tolist(),
                            source=j,
                            second=t if a == "two-views" else None,
                        )
                        break
            events[a].append(row)
    return events


def collect(inp, dest, up):
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=up, text=True).strip()
        != UPSTREAM
    ):
        raise ValueError("different external refiner")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "Utils.py", "learning"],
        cwd=up,
        check=True,
    )
    sys.path.insert(0, str(up))
    import cv2
    import torch
    import nvdiffrast.torch as dr
    from Utils import set_seed
    from learning.training.predict_pose_refine import PoseRefinePredictor

    set_seed(0)
    cv2.setNumThreads(1)
    ctx = dr.RasterizeCudaContext()
    model = PoseRefinePredictor()
    inputs = json.loads(gzip.decompress(inp.read_bytes()))
    rows = {a: [] for a in ARMS}
    with torch.inference_mode():
        for r in inputs:
            packet = Path(r["file"])
            if sha(packet) != r["archive_sha256"]:
                raise ValueError("input changed")
            with ZipFile(packet) as z:
                v = (
                    trace(
                        z,
                        int(r["stream"].split("/")[-1].split(".")[0]),
                        r["poses"],
                        r["filled"],
                        model,
                        ctx,
                    )
                    if None in r["poses"]
                    else {a: [] for a in ARMS}
                )
            for a in ARMS:
                rows[a].append(
                    dict(
                        stream=r["stream"],
                        baseline=r["baseline"],
                        archive_sha256=r["archive_sha256"],
                        events=v[a],
                    )
                )
    for a in ARMS:
        f = dest / a
        f.mkdir(exist_ok=True, parents=True)
        report = dict(
            tracks=rows[a],
            upstream=UPSTREAM,
            driver_sha256=sha(Path(__file__)),
            refiner_ckpt_sha256=sha(Path(model.cfg.ckpt_dir)),
            refiner_config_sha256=sha(up / "weights" / model.run_name / "config.yml"),
            input_manifest_sha256=sha(inp),
        )
        (f / "transfer-decisions.json.gz").write_bytes(
            gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    cmd = sub.add_parser("stage")
    cmd.add_argument("cache", type=Path)
    cmd.add_argument("out", type=Path)
    cmd = sub.add_parser("collect")
    cmd.add_argument("input", type=Path)
    cmd.add_argument("out", type=Path)
    cmd.add_argument("upstream", type=Path)
    cmd = sub.add_parser("score")
    cmd.add_argument("cache", type=Path)
    args = parser.parse_args()
    if args.stage == "stage":
        stage(args.cache, args.out)
    elif args.stage == "collect":
        collect(args.input, args.out, args.upstream)
    else:
        import evaluate_descriptor_gaps as ev

        for arm in ARMS:
            ev.OUT = ev.PC / "sensor-mesh-refinement" / arm
            ev.score(args.cache, "transfer")
