"""Verify paired SDK inputs, evidence and two independent pose scores for range rejection."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from assess import HERE, full_score
from prepare import CASES, decode_grid, sha
from rigid_extent import RigidExtent


def evaluate(cache, work, archive, tag="rigid-extent"):
    prior = json.loads((HERE / "results.json").read_bytes())["streams"]
    report = {}
    with (
        archive.open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as saved,
    ):
        for folder, rec, cam, obj, model in CASES:
            label = f"{rec}-{cam}-{obj}"
            src = cache / folder
            meta = json.loads(
                (cache / "partial-depth-oracle" / label / "plan.json").read_bytes()
            )
            original = cache / "partial-depth-oracle" / label / "original.json.gz"
            modified = work / label / (tag + ".json.gz")
            old, new = [
                json.loads(gzip.decompress(f.read_bytes()))
                for f in (original, modified)
            ]
            previous = prior[label]["scores"]["original"]
            if sha(original) != previous["trajectory_sha256"]:
                raise ValueError("old trajectory changed")
            for k in (
                "host_boot_sha256",
                "gpu",
                "target",
                "frames",
                "implementation",
                "backend",
            ):
                if new[k] != old[k]:
                    raise ValueError(f"changed worker or registered target {k}")
            shard = src / "data" / meta["subject"] / (rec + ".tar")
            model_file = src / "models" / model / "points.xyz"
            if (
                sha(shard) != prior[label]["source_sha256"]
                or sha(model_file) != prior[label]["scoring_points_sha256"]
            ):
                raise ValueError("reference data differs")
            packet = src / "inputs" / meta["original_packet"]
            filtered = (
                work
                / label
                / json.loads((work / label / (tag + ".json")).read_bytes())["file"]
            )
            if old["archive_sha256"] != sha(packet) or new["archive_sha256"] != sha(
                filtered
            ):
                raise ValueError("trajectory packet differs")
            ref = []
            changed = []
            state = RigidExtent(verify_layer=tag == "verified-extent")
            with (
                ZipFile(packet) as a,
                ZipFile(filtered) as b,
                tarfile.open(shard) as tf,
            ):
                slot = yaml.safe_load(tf.extractfile("meta.yml"))["ycb_ids"].index(obj)
                if set(a.namelist()) != set(b.namelist()) or any(
                    a.read(n) != b.read(n)
                    for n in a.namelist()
                    if not n.startswith("depth/")
                ):
                    raise ValueError("non-depth input changed")
                k = np.array(
                    json.loads(a.read("camera.json"))["intrinsics"], dtype=np.float64
                )
                h = hashlib.sha256(k.tobytes())
                for i in range(old["frames"]):
                    stem = f"{i:06d}"
                    mask = decode_grid(a, "seg", stem) == obj
                    depth = decode_grid(a, "depth", stem)
                    expected, _ = state.apply(depth, mask, k)
                    result = decode_grid(b, "depth", stem)
                    if not np.array_equal(expected, result):
                        raise ValueError(
                            "modified sensor packet differs from public filter replay"
                        )
                    changed.append(int(np.count_nonzero(depth != result)))
                    rgb = cv2.cvtColor(
                        cv2.imdecode(
                            np.frombuffer(a.read(f"rgb/{stem}.jpg"), np.uint8),
                            cv2.IMREAD_COLOR,
                        ),
                        cv2.COLOR_BGR2RGB,
                    )
                    frame = hashlib.sha256(stem.encode())
                    for item in (rgb, result, mask):
                        frame.update(item)
                    h.update(frame.digest())
                    with np.load(
                        io.BytesIO(tf.extractfile(f"{cam}/labels_{stem}.npz").read())
                    ) as lab:
                        gt = lab["pose_y"][slot]
                    ref.append(np.vstack((gt, [0, 0, 0, 1])) if gt.any() else None)
                if h.hexdigest() != new["decoded_inputs_sha256"]:
                    raise ValueError("worker's decoded inputs differ")
            mesh = np.loadtxt(model_file)
            scores = {
                k: full_score(v["poses"], ref, mesh)
                for k, v in (("original", old), ("filtered", new))
            }
            if any(v != previous[k] for k, v in scores["original"].items()):
                raise ValueError("original scores failed to reproduce")
            report[label] = dict(
                scores=scores,
                src_sha256=sha(packet),
                filtered_sha256=sha(filtered),
                worker_sha256=sha(modified),
                filtered_inputs_sha256=h.hexdigest(),
                removed=changed,
            )
            content = modified.read_bytes()
            item = tarfile.TarInfo(f"{label}/{tag}.json.gz")
            item.size = len(content)
            saved.addfile(item, io.BytesIO(content))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tag", choices=("rigid-extent", "verified-extent"), default="rigid-extent"
    )
    for k in ("cache", "work", "archive"):
        p.add_argument(k, type=Path)
    print(json.dumps(evaluate(**vars(p.parse_args())), indent=2, allow_nan=False))
