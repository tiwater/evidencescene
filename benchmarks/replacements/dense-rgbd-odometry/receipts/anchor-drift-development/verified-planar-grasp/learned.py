"""Causal gap-recovery experiment with two prior observations and GPU point re-detection."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from tapnet.torch.tapir_model import TAPIR

from observations import crop

MODEL_SHA256 = "87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f"


def snapshot(image, depth, mask, i):
    view = crop(image, mask)
    if view is None:
        return None
    tile, support, origin, scale = view
    return i, tile, support, origin, scale


def sensor_points(uv, view, depth):
    xy = (uv - view[3]) / view[4]
    pixel = np.rint(xy).astype(int)
    return [
        [
            round(float(x), 3),
            round(float(y), 3),
            int(depth[v, u])
            if 0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]
            else 0,
        ]
        for (x, y), (u, v) in zip(xy, pixel)
    ]


def queries(view):
    gray = cv2.cvtColor(view[1], cv2.COLOR_RGB2GRAY)
    mask = cv2.erode(view[2], np.ones((3, 3), np.uint8))
    y, x = np.nonzero(mask)
    if len(x) < 12:
        return None
    strength = cv2.cornerMinEigenVal(gray, 5)
    cells = (y // 8) * 24 + x // 8
    order = np.lexsort((-strength[y, x], cells))
    chosen = order[np.unique(cells[order], return_index=True)[1]]
    if len(chosen) > 64:
        chosen = chosen[np.linspace(0, len(chosen) - 1, 64, dtype=int)]
    if len(chosen) < 8:
        return None
    return np.column_stack((x[chosen], y[chosen])).astype(np.float32)


class LearnedTracks:
    def __init__(self, checkpoint):
        with checkpoint.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != MODEL_SHA256:
                raise ValueError(checkpoint)
        self.model = TAPIR(pyramid_level=1, use_casual_conv=True)
        self.model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        self.model = self.model.cuda().eval()

    def features(self, view):
        tensor = torch.from_numpy(view[1]).cuda().float()[None, None] / 127.5 - 1
        return tensor, self.model.get_feature_grids(tensor, is_training=False)

    def start(self, view, depth, uv):
        frames, grid = self.features(view)
        coords = np.column_stack((np.zeros(len(uv)), uv[:, 1], uv[:, 0])).astype(
            np.float32
        )
        feat = self.model.get_query_features(
            frames,
            is_training=False,
            query_points=torch.from_numpy(coords)[None].cuda(),
            feature_grids=grid,
        )
        state = self.model.construct_initial_causal_state(
            len(uv), len(feat.resolutions) - 1
        )
        state = [
            {key: value.to("cuda") for key, value in block.items()} for block in state
        ]
        return [view[0], feat, state, sensor_points(uv, view, depth)]

    def step(self, view, depth, bank, grid):
        out = self.model.estimate_trajectories(
            view[1].shape[:2],
            is_training=False,
            feature_grids=grid,
            query_features=bank[1],
            query_points_in_video=None,
            query_chunk_size=64,
            causal_context=bank[2],
            get_causal_context=True,
        )
        bank[2] = out["causal_context"]
        uv = out["tracks"][-1][0, :, 0].cpu().numpy()
        visible = (
            (
                (1 - out["occlusion"][-1].sigmoid())
                * (1 - out["expected_dist"][-1].sigmoid())
                > 0.5
            )[0, :, 0]
            .cpu()
            .numpy()
        )
        uv_int = np.rint(uv).astype(int)
        x, y = uv_int.T
        keep = (
            visible
            & (x >= 0)
            & (y >= 0)
            & (x < 192)
            & (y < 192)
            & (view[2][y.clip(0, 191), x.clip(0, 191)] > 0)
        )
        return [
            [bank[0], int(j), *val]
            for j, val in zip(
                np.flatnonzero(keep), sensor_points(uv[keep], view, depth)
            )
        ]


@torch.inference_mode()
def evaluate(model, data, paired, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((paired / "rows.json").read_text())
    indexed = {(r["subject"], r["session"], r["camera"], r["target"]): r for r in rows}
    with tarfile.open(paired / "paired-tracks.tar.gz") as tar:
        for clip in json.loads((data / "plan.json").read_bytes()):
            source = data / "inputs" / clip["filename"]
            key = [clip[k] for k in ("subject", "session", "camera")]
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if not source.stem.endswith(digest):
                raise ValueError(source)
            output = out / (source.stem + ".json.gz")
            if output.exists():
                prev = json.loads(gzip.decompress(output.read_bytes()))
                if prev["source_sha256"] != digest or set(
                    map(int, prev["tracks"])
                ) != set(clip["objects"]):
                    raise ValueError(output)
                continue
            trace = {}
            with ZipFile(source) as z:
                for target in clip["objects"]:
                    ref = indexed[(*key, target)]
                    raw = tar.extractfile(
                        f"results/candidate/{'--'.join(key)}/{target}.json.gz"
                    ).read()
                    if (
                        hashlib.sha256(raw).hexdigest()
                        != ref["trajectory_sha256"]["sdk-cuda"]
                    ):
                        raise ValueError(target)
                    prior = json.loads(gzip.decompress(raw))["poses"]
                    frames = {}
                    trace[target] = frames
                    if all(p is not None for p in prior):
                        continue
                    recent = []
                    banks = []
                    active = False
                    for i, pose in enumerate(prior):

                        def decode(kind, ext):
                            return cv2.imdecode(
                                np.frombuffer(
                                    z.read(f"{kind}/{i:06d}.{ext}"), np.uint8
                                ),
                                -1,
                            )

                        depth = decode("depth", "png")
                        mask = np.uint8(decode("seg", "png") == target)
                        view = snapshot(
                            cv2.cvtColor(decode("rgb", "jpg"), cv2.COLOR_BGR2RGB),
                            depth,
                            mask,
                            i,
                        )
                        if pose is not None:
                            active = False
                            banks.clear()
                            if view is not None:
                                uv = queries(view)
                                if uv is not None:
                                    recent.append((view, depth, uv))
                                    recent = recent[-9:]
                            continue
                        if view is None:
                            continue
                        if not active:
                            active = True
                            available = [v for v in recent if i - v[0][0] <= 16]
                            if available:
                                older = [
                                    v
                                    for v in available
                                    if available[-1][0][0] - v[0][0] >= 4
                                ]
                                for anchor in ([older[-1]] if older else []) + [
                                    available[-1]
                                ]:
                                    bank = model.start(*anchor)
                                    banks.append(bank)
                                    seed = frames.setdefault(bank[0], [])
                                    seed[:] = [
                                        [bank[0], j, *v] for j, v in enumerate(bank[3])
                                    ]
                        if not banks:
                            continue
                        _, grid = model.features(view)
                        frames[i] = [
                            v for b in banks for v in model.step(view, depth, b, grid)
                        ]
                    print(
                        clip["session"],
                        clip["camera"],
                        target,
                        "gap frames",
                        sum(p is None for p in prior),
                        flush=True,
                    )
                value = dict(
                    source_sha256=digest,
                    tracks={t: sorted(frames.items()) for t, frames in trace.items()},
                )
                tmp = output.with_suffix(".partial")
                tmp.write_bytes(
                    gzip.compress(
                        json.dumps(value, separators=(",", ":")).encode(), mtime=0
                    )
                )
                tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "paired", "checkpoint", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    evaluate(LearnedTracks(args.checkpoint), args.data, args.paired, args.out)
