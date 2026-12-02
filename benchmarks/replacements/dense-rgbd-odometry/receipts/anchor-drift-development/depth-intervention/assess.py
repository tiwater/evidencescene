"""Audit changed depth pixels and score the labeled development diagnostics separately from publication data."""

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml
from prepare import CASES, VARIANTS, sha

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2]
sys.path.insert(0, str(BENCH))
from audit_development_poses import independent_score
from qualify import polar_so3, score


def check_pixels(paths, meta, target, calibration):
    count = Counter()
    decoded = {}
    with ExitStack() as stack:
        packets = {
            tag: stack.enter_context(ZipFile(path)) for tag, path in paths.items()
        }
        original = packets["original"]
        for f in original.namelist():
            if f.startswith("depth/"):
                continue
            buf = original.read(f)
            if any(p.read(f) != buf for p in packets.values()):
                raise ValueError(f"changed non-depth input {f}")
        for arm in paths:
            decoded[arm] = hashlib.sha256(calibration.tobytes())
        for i, stats in enumerate(meta["frames"]):
            stem = f"{i:06d}"

            def grid(src, name):
                return cv2.imdecode(np.frombuffer(src.read(name), np.uint8), -1)

            mask = grid(original, f"seg/{stem}.png") == target
            rgb = cv2.cvtColor(grid(original, f"rgb/{stem}.jpg"), cv2.COLOR_BGR2RGB)
            depths = {
                tag: grid(src, f"depth/{stem}.png") for tag, src in packets.items()
            }
            z = depths["original"]
            for tag, g in depths.items():
                if np.any(g[~mask] != z[~mask]):
                    raise ValueError("background depth changed")
                frame = hashlib.sha256(stem.encode())
                for pixels in (rgb, g, mask):
                    frame.update(pixels)
                decoded[tag].update(frame.digest())
            removed = depths["remove_discrepant"]
            corrected = depths["correct_measured"]
            bad = removed != z
            dense = depths["fill_and_correct"]
            if (
                np.any(removed[bad])
                or bad.sum() != stats["too_near"] + stats["too_far"]
                or not np.array_equal(corrected != z, bad)
                or np.any(np.abs(corrected[bad].astype(np.int32) - z[bad]) <= 10)
                or not np.array_equal(
                    depths["fill_missing_only"], np.where(z == 0, dense, z)
                )
                or not np.array_equal(dense[z != 0], corrected[z != 0])
                or np.count_nonzero((z == 0) & (dense > 0)) != stats["missing"]
                or not np.array_equal(
                    depths["correct_initial_only"], corrected if i == 0 else z
                )
                or not np.array_equal(
                    depths["correct_after_initial"], z if i == 0 else corrected
                )
            ):
                raise ValueError("incorrect oracle intervention")
            guessed = depths["bracketed-depth"]
            filled = guessed != z
            if np.any(z[filled]) or np.any(guessed[filled] == 0):
                raise ValueError(
                    "sensor interpolation must preserve every measured range"
                )
            check = filled & (dense > 0)
            errors = np.abs(guessed[check].astype(np.int32) - dense[check])
            count.update(
                bracketed=int(filled.sum()),
                bracketed_with_reference=int(check.sum()),
                bracketed_within_10mm=int((errors <= 10).sum()),
                bracketed_within_25mm=int((errors <= 25).sum()),
            )
            filtered = depths["background-filter"]
            reject = filtered != z
            if np.any(filtered[reject]):
                raise ValueError("sensor filter introduced a new reading")
            count.update(
                flagged=int(reject.sum()),
                confirmed=int((reject & bad).sum()),
                oracle_discrepant=int(bad.sum()),
            )
    return dict(count), {k: v.hexdigest() for k, v in decoded.items()}


def full_score(poses, truth, mesh):
    trajectory = [polar_so3(p) for p in poses]
    a = independent_score(trajectory, truth, mesh)
    valid = [i for i, v in enumerate(truth) if v is not None]
    b = score([trajectory[i] for i in valid], [truth[i] for i in valid], mesh)
    if any(abs(v - b[k]) > (1e-10 if k == "auc" else 0) for k, v in a.items()):
        raise ValueError("two scorers disagree")
    severe = []
    if trajectory[0] is not None:
        gauge = np.linalg.inv(trajectory[0]) @ truth[0]
        for i in valid[1:]:
            if trajectory[i] is None:
                continue
            relative = (trajectory[i] @ gauge)[:3, :3].T @ truth[i][:3, :3]
            angle = float(
                np.rad2deg(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
            )
            if angle > 90:
                severe.append({"frame": i, "angle_deg": angle})
    if len(severe) != a["over90"]:
        raise ValueError("severe rotation frame list disagrees with independent scorer")
    a["severe_rotations"] = severe
    return a


def assess(cache, work, output):
    result = {}
    archived = HERE.parent / "local-exact-motion-votes"
    original_results = json.loads((archived / "stream-results.json").read_bytes())[
        "streams"
    ]
    identity = None
    with ExitStack() as stack:
        archive = stack.enter_context(
            tarfile.open(archived / "raw-trials.tar.gz", "r:gz")
        )
        writer = stack.enter_context(
            gzip.GzipFile(
                filename="",
                fileobj=stack.enter_context(
                    (output / "trajectories.tar.gz").open("wb")
                ),
                mode="wb",
                mtime=0,
            )
        )
        saved = stack.enter_context(tarfile.open(fileobj=writer, mode="w"))
        for folder, session, camera, target, model in CASES:
            name = f"{session}-{camera}-{target}"
            dest = work / name
            meta = json.loads((dest / "plan.json").read_bytes())
            if meta["subject"] not in ("20200709-subject-01", "20200813-subject-02"):
                raise ValueError("expected opened development recordings")
            paths = {
                "original": cache / folder / "inputs" / meta["original_packet"],
                **{tag: dest / meta["variants"][tag] for tag in VARIANTS},
                "bracketed-depth": dest
                / json.loads((dest / "bracketed-depth.json").read_bytes())["file"],
                "background-filter": dest
                / json.loads((dest / "background-filter.json").read_bytes())["file"],
            }
            with ZipFile(paths["original"]) as packet:
                k = np.asarray(
                    json.loads(packet.read("camera.json"))["intrinsics"],
                    dtype=np.float64,
                )
            filter_counts, decoded = check_pixels(paths, meta, target, k)
            raw = archive.extractfile(f"{name}/control-1.json.gz").read()
            if (
                hashlib.sha256(raw).hexdigest()
                != original_results[name]["trials"]["control-1"]["raw_sha256"]
            ):
                raise ValueError("archived SDK control digest differs")
            previous = json.loads(gzip.decompress(raw))
            shard = cache / folder / "data" / meta["subject"] / (session + ".tar")
            if sha(shard) != meta["source_sha256"]:
                raise ValueError("development reference shard differs")
            ref = []
            with tarfile.open(shard) as tf:
                slot = yaml.safe_load(tf.extractfile("meta.yml"))["ycb_ids"].index(
                    target
                )
                for i in range(previous["frames"]):
                    with np.load(
                        io.BytesIO(
                            tf.extractfile(f"{camera}/labels_{i:06d}.npz").read()
                        ),
                        allow_pickle=False,
                    ) as lab:
                        pose = lab["pose_y"][slot]
                    ref.append(np.vstack([pose, [0, 0, 0, 1]]) if pose.any() else None)
            mesh = np.loadtxt(cache / folder / "models" / model / "points.xyz")
            metrics = {}
            for tag, path in paths.items():
                file = dest / (tag + ".json.gz")
                row = json.loads(gzip.decompress(file.read_bytes()))
                if (
                    row["archive_sha256"] != sha(path)
                    or row["decoded_inputs_sha256"] != decoded[tag]
                    or row["target"] != target
                    or row["frames"] != len(ref)
                ):
                    raise ValueError(
                        f"SDK input hash or frame count differs in {name}/{tag}"
                    )
                if (
                    row["implementation"] != previous["implementation"]
                    or row["gpu"] != previous["gpu"]
                ):
                    raise ValueError(
                        "tracker source, recorded environment or device differs from prior SDK"
                    )
                if identity is None:
                    identity = (
                        row["gpu"],
                        row["implementation"],
                        row["host_boot_sha256"],
                    )
                if identity != (
                    row["gpu"],
                    row["implementation"],
                    row["host_boot_sha256"],
                ):
                    raise ValueError("mixed diagnostic worker or boot")
                if tag == "original" and row["poses"] != previous["poses"]:
                    raise ValueError(
                        "original depth failed to reproduce the archived trajectory"
                    )
                data = file.read_bytes()
                member = tarfile.TarInfo(f"{name}/{tag}.json.gz")
                member.size = len(data)
                saved.addfile(member, io.BytesIO(data))
                metrics[tag] = dict(
                    **full_score(row["poses"], ref, mesh),
                    packet_sha256=row["archive_sha256"],
                    decoded_inputs_sha256=decoded[tag],
                    trajectory_sha256=sha(file),
                    new_published_frames=[
                        i
                        for i, (a, b) in enumerate(
                            zip(previous["poses"], row["poses"], strict=True)
                        )
                        if i and a is None and b is not None
                    ],
                    lost_published_frames=[
                        i
                        for i, (a, b) in enumerate(
                            zip(previous["poses"], row["poses"], strict=True)
                        )
                        if i and a is not None and b is None
                    ],
                )
            result[name] = {
                "source_sha256": meta["source_sha256"],
                "mesh_sha256": meta["mesh_sha256"],
                "scoring_points_sha256": sha(
                    cache / folder / "models" / model / "points.xyz"
                ),
                "depth_counts": meta["frames"],
                "sensor_filter_counts": filter_counts,
                "scores": metrics,
            }
    return {"gpu": identity[0], "boot_sha256": identity[2], "streams": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "work", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    print(
        json.dumps(
            assess(args.cache, args.work, args.output), indent=2, allow_nan=False
        )
    )
