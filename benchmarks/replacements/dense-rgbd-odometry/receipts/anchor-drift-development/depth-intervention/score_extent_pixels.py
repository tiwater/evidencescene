"""Audit the fraction of removed sensor pixels that disagree with the annotated surface."""

import argparse
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from assess import HERE, sha
from prepare import decode_grid, render, triangles
from rigid_extent import RigidExtent
from score_dex_pair import MODELS
from transfer_reentry import COHORTS


def collect(cache, all_targets=False, verify_layer=False):
    work = cache / "material-motion-audit"
    meta = {
        (r["subject"], r["recording"], r["camera"], r["target"]): r
        for r in json.loads((work / "surfaces.json").read_bytes())
    }
    total = Counter()
    output = []
    for suffix, folder in COHORTS.items():
        receipt = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        archive = (
            receipt.parent
            / json.loads((receipt / "archived-native-accuracy.json").read_bytes())[
                "native_receipt"
            ]
        )
        native = {
            (r["subject"], r["session"], r["camera"], r["target"]): r
            for r in json.loads((archive / "rows.json").read_bytes())
        }
        packets = {
            (r["session"], r["camera"]): r
            for r in json.loads((cache / folder / "plan.json").read_bytes())
        }
        for row in json.loads((receipt / "summary.json").read_bytes())["rows"]:
            if not all_targets and not row["grasped"]:
                continue
            sub, rec, cam, obj = key = tuple(
                row[k] for k in ("subject", "session", "camera", "target")
            )
            if sub not in ("20200709-subject-01", "20200813-subject-02"):
                raise ValueError("opened development subjects only")
            packet = packets[rec, cam]
            expected = meta.pop(key, None)
            shard = cache / folder / "data" / sub / (rec + ".tar")
            path = cache / folder / "inputs" / packet["filename"]
            model = work / "models" / MODELS[obj - 1] / "textured_simple.obj"
            if (
                sha(shard) != native[key]["action_sha256"]
                or (expected is not None and sha(model) != expected["model_sha256"])
                or not path.stem.endswith(sha(path))
            ):
                raise ValueError("changed development data")
            xyz, faces = triangles(model)
            frames = []
            shared = work / f"{rec}-{cam}-{obj}" / "rigid-extent.json"
            reference = (
                json.loads(shared.read_bytes())["changed_pixels"]
                if shared.exists() and not verify_layer
                else None
            )
            state = RigidExtent(verify_layer)
            with ZipFile(path) as packetfile, tarfile.open(shard) as tf:
                info = json.loads(packetfile.read("camera.json"))
                k = np.asarray(info["intrinsics"])
                slot = yaml.safe_load(tf.extractfile("meta.yml"))["ycb_ids"].index(obj)
                for i in range(info["frames"]):
                    d = decode_grid(packetfile, "depth", f"{i:06d}")
                    mask = decode_grid(packetfile, "seg", f"{i:06d}") == obj
                    filtered, evidence = state.apply(d, mask, k)
                    delta = filtered != d
                    if reference is not None and int(delta.sum()) != reference[i]:
                        raise ValueError("source filter replay differs")
                    if (delta & (~mask | (d == 0) | (filtered != 0))).any():
                        raise ValueError("filter modifies a non-target measurement")
                    measured = mask & (d > 0)
                    with np.load(
                        io.BytesIO(tf.extractfile(f"{cam}/labels_{i:06d}.npz").read())
                    ) as archive:
                        pose = archive["pose_y"][slot]
                    if not pose.any():
                        frames.append(None)
                        continue
                    truth = 1000.0 * render(
                        xyz @ pose[:, :3].T + pose[:, 3], faces, k, *d.shape
                    )
                    valid = measured & np.isfinite(truth)
                    err = abs(d - truth)
                    counts = {
                        "measured_labeled": int(valid.sum()),
                        "removed": int(delta.sum()),
                        "removed_labeled": int((delta & valid).sum()),
                    }
                    for key, selection in (
                        ("within10", err <= 10),
                        ("over50", err > 50),
                    ):
                        counts[key] = int((valid & selection).sum())
                        counts["removed_" + key] = int(
                            (delta & valid & selection).sum()
                        )
                    total.update(counts)
                    frames.append(dict(frame=i, counts=counts, evidence=evidence))
            output.append(
                dict(
                    subject=sub,
                    recording=rec,
                    camera=cam,
                    target=obj,
                    grasped=row["grasped"],
                    source_sha256=sha(path),
                    mesh_sha256=sha(model),
                    reference_sha256=sha(shard),
                    frames=frames,
                )
            )
    if meta or len(output) != (202 if all_targets else 48):
        raise ValueError("incomplete development roster")
    return dict(totals=dict(total), streams=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--verify-layer", action="store_true")
    p.add_argument("--all-targets", action="store_true")
    print(
        json.dumps(
            collect(**vars(p.parse_args())), allow_nan=False, separators=(",", ":")
        )
    )
