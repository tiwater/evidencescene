"""Compare the live SDK on original input with the separately filtered packet replay."""

import argparse
import gzip
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import yaml

from assess import BENCH, HERE, full_score, sha
from audit_local_sdk_identity import expected_sources
from diagnose_dex_native_only import measure
from prepare import CASES
from qualify import polar_so3

REVISION = "1c2d339a206fc85ebcd77abc3e8dc15d848754a3"


def check(cache, work, archive, registration_only=False):
    revision = (
        "d5bfc50fcde699e242d8a92a77152f78047d558a" if registration_only else REVISION
    )
    paired = json.loads(
        (cache / "material-motion-audit/verified-score.json").read_bytes()
    )
    report = {}
    with (
        archive.open("xb") as out,
        gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as saved,
    ):
        for folder, rec, cam, obj, model in CASES:
            label = f"{rec}-{cam}-{obj}"
            sub = next(
                c["subject"]
                for c in json.loads((cache / folder / "plan.json").read_bytes())
                if c["session"] == rec
            )
            name = f"{sub}/{rec}/{cam}/{obj}.json.gz"
            raw = work / "trajectories" / name
            r = json.loads(gzip.decompress(raw.read_bytes()))
            other = cache / "material-motion-audit" / label / "verified-extent.json.gz"
            o = json.loads(gzip.decompress(other.read_bytes()))
            baseline = cache / "partial-depth-oracle" / label / "original.json.gz"
            b = json.loads(gzip.decompress(baseline.read_bytes()))
            harness = (
                work
                / ("normal" if "planar" in folder else "diagnostic")
                / BENCH.relative_to(BENCH.parents[2])
                / "replay_dex_observations.py"
            )
            cohort = "-sixth" if "planar" in folder else "-fifth"
            receipt = (
                HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + cohort)
            )
            old_row = next(
                row
                for row in json.loads((receipt / "summary.json").read_bytes())["rows"]
                if (row["subject"], row["session"], row["camera"], row["target"])
                == (sub, rec, cam, obj)
            )
            with tarfile.open(receipt / "candidate-tracks.tar.gz") as tf:
                archived_blob = tf.extractfile(name).read()
            import hashlib

            if (
                hashlib.sha256(archived_blob).hexdigest()
                != old_row["candidate"]["trajectory_sha256"]
            ):
                raise ValueError("original registered worker fingerprint differs")
            archived = json.loads(gzip.decompress(archived_blob))
            if (
                archived["poses"] != b["poses"]
                or archived["decoded_inputs_sha256"] != b["decoded_inputs_sha256"]
            ):
                raise ValueError("original registered worker and packet control differ")
            sources = expected_sources(BENCH.parents[2], revision, harness)
            if (
                r["archive_sha256"] != paired[label]["src_sha256"]
                or r["decoded_inputs_sha256"] != b["decoded_inputs_sha256"]
                or r["implementation"]
                != {**archived["implementation"], "python_sources": sources}
            ):
                raise ValueError("registered input, model or worker differs")
            if sha(other) != paired[label]["worker_sha256"] or any(
                r[k] != o[k]
                for k in ("target", "backend", "frames", "host_boot_sha256", "gpu")
            ):
                raise ValueError("packet ablation differs")
            identical = 0
            missing = 0
            for x, y in zip(r["poses"], o["poses"], strict=True):
                if x is None and y is None:
                    missing += 1
                elif (
                    x is None
                    or y is None
                    or np.asarray(x, dtype="<f8").tobytes()
                    != np.asarray(y, dtype="<f8").tobytes()
                ):
                    if not registration_only:
                        raise ValueError(
                            "integrated tracker differs from filtered replay"
                        )
                else:
                    identical += 1
            shard = cache / folder / "data" / sub / (rec + ".tar")
            refs = []
            with tarfile.open(shard) as tf:
                slot = yaml.safe_load(tf.extractfile("meta.yml"))["ycb_ids"].index(obj)
                for i in range(r["frames"]):
                    with np.load(
                        io.BytesIO(tf.extractfile(f"{cam}/labels_{i:06d}.npz").read())
                    ) as lab:
                        gt = lab["pose_y"][slot]
                    refs.append(np.vstack([gt, [0, 0, 0, 1]]) if gt.any() else None)
            points = np.loadtxt(cache / folder / "models" / model / "points.xyz")
            scores = full_score(r["poses"], refs, points)
            if not registration_only and scores != paired[label]["scores"]["filtered"]:
                raise ValueError("scores differ")
            axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
            centroid = np.r_[points.mean(axis=0), 1.0]
            errors = []
            for i in range(1, r["frames"]):
                metrics = {}
                for arm, rawposes in (("old", b["poses"]), ("live", r["poses"])):
                    if (
                        rawposes[0] is not None
                        and rawposes[i] is not None
                        and refs[i] is not None
                    ):
                        gauge = np.linalg.solve(polar_so3(rawposes[0]), refs[0])
                        m = measure(
                            polar_so3(rawposes[i]) @ gauge,
                            polar_so3(refs[i]),
                            points,
                            centroid,
                            axis,
                        )
                        metrics[arm] = {
                            k: m[k] for k in ("add_mm", "rotation_deg", "centroid_mm")
                        }
                errors.append(dict(frame=i, **metrics))
            report[name] = dict(
                frames=r["frames"],
                identical_matrices=identical,
                matched_missing=missing,
                registered_input_sha256=r["archive_sha256"],
                decoded_sha256=r["decoded_inputs_sha256"],
                live_trajectory_sha256=sha(raw),
                scores=scores,
                errors=errors,
            )
            blob = raw.read_bytes()
            item = tarfile.TarInfo(name)
            item.size = len(blob)
            saved.addfile(item, io.BytesIO(blob))
    return dict(revision=revision, streams=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registration-only", action="store_true")
    for key in ("cache", "work", "archive"):
        p.add_argument(key, type=Path)
    print(json.dumps(check(**vars(p.parse_args())), indent=2, allow_nan=False))
