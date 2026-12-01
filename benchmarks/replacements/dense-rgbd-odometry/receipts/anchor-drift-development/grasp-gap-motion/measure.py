"""Reconstruct motion and paired accuracy during every opened grasp-target outage."""

import argparse
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "depth-intervention"))
from assess import full_score, sha
from compare_dex_development_accuracy import track
from diagnose_dex_native_only import measure
from qualify import polar_so3
from score_dex_pair import MODELS
from transfer_reentry import COHORTS


def matched_scores(raw, expected, refs, mesh):
    actual = full_score(raw["poses"], refs, mesh)
    for key in ("published", "over90", "denominator", "auc"):
        if abs(actual[key] - expected[key]) > (1e-10 if key == "auc" else 0):
            raise ValueError(
                f"archived result disagrees with original annotation: {key}"
            )
    gauge = (
        None
        if raw["poses"][0] is None
        else np.linalg.solve(polar_so3(raw["poses"][0]), refs[0])
    )
    return [
        None if pose is None or gauge is None else polar_so3(pose) @ gauge
        for pose in raw["poses"]
    ]


def motion_rows(
    poses, native, refs, methods, mesh, center, axis, bearings=None, forecasts=None
):
    rows = []
    last = None
    for i, (sdk, gt) in enumerate(zip(poses, refs, strict=True)):
        if sdk is None or gt is None:
            continue
        gt = polar_so3(gt)
        record = {"frame": i, "method": methods.get(i)}
        comparisons = {"sdk": sdk, "native": native[i]}
        if last is not None:
            motion = sdk @ np.linalg.inv(poses[last])
            record["interval"] = i - last
            comparisons["perfect_previous"] = motion @ polar_so3(refs[last])
            comparisons["unmoved"] = polar_so3(refs[last])
            if bearings is not None:
                from ray_motion import check, correspondences

                observed, k = bearings
                a, b = correspondences(observed.get(last, []), observed.get(i, []))
                from bearing_translation import refit

                refit_motion = refit(a, b, motion, k)
                if refit_motion is not None:
                    comparisons["refit_perfect_previous"] = refit_motion @ polar_so3(
                        refs[last]
                    )
                    comparisons["refit"] = refit_motion @ poses[last]
                hypotheses = {
                    "sdk": motion,
                    "reference": gt @ np.linalg.inv(polar_so3(refs[last])),
                    "identity": np.eye(4),
                }
                if native[last] is not None and native[i] is not None:
                    hypotheses["native"] = native[i] @ np.linalg.inv(native[last])
                record["ray_checks"] = {
                    key: check(a, b, m, k) for key, m in hypotheses.items()
                }

        if forecasts is not None:
            prediction = forecasts[str(i)]
            record["bearing_stage"] = prediction["stage"]
            if prediction["stage"] == "accepted":
                predicted = polar_so3(prediction["pose"]) @ forecasts["gauge"]
                comparisons["bearing"] = predicted
                if last is not None:
                    comparisons["bearing_perfect_previous"] = (
                        predicted @ np.linalg.inv(poses[last]) @ polar_so3(refs[last])
                    )
        for key, pose in comparisons.items():
            if pose is not None:
                metrics = measure(pose, gt, mesh, center, axis)
                record[key] = {
                    k: metrics[k] for k in ("add_mm", "rotation_deg", "centroid_mm")
                }
        rows.append(record)
        last = i
    return rows


def score(cache, published=False, observations=None, predictions=None):
    groups = []
    pending = {}
    if predictions is not None:
        entries = json.loads(predictions.read_bytes())
        pending = {r["name"]: r for r in entries}
        if not published or len(entries) != len(pending) or len(entries) != 48:
            raise ValueError("expected forecasts for every opened grasp stream")
    for suffix, folder in COHORTS.items():
        data = cache / folder
        packets = {
            (c["session"], c["camera"]): c
            for c in json.loads((data / "plan.json").read_bytes())
        }
        sdk = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        native = (
            sdk.parent
            / json.loads((sdk / "archived-native-accuracy.json").read_bytes())[
                "native_receipt"
            ]
        )
        reference = {
            (r["subject"], r["session"], r["camera"], r["target"]): r
            for r in json.loads((native / "rows.json").read_bytes())
        }
        with (
            tarfile.open(sdk / "candidate-tracks.tar.gz") as local,
            tarfile.open(native / "paired-tracks.tar.gz") as remote,
        ):
            for row in json.loads((sdk / "summary.json").read_bytes())["rows"]:
                if not row["grasped"]:
                    continue
                sub, rec, cam, obj = (
                    row[k] for k in ("subject", "session", "camera", "target")
                )
                ref = reference[sub, rec, cam, obj]
                if (
                    sub not in ("20200709-subject-01", "20200813-subject-02")
                    or not ref["grasp_target"]
                    or ref["status"] != "scored"
                ):
                    raise ValueError("unexpected development roster")
                a = track(
                    local,
                    f"{sub}/{rec}/{cam}/{obj}.json.gz",
                    row["candidate"]["trajectory_sha256"],
                )
                b = track(
                    remote,
                    f"results/control/{sub}--{rec}--{cam}/{obj}.json.gz",
                    ref["trajectory_sha256"]["bundletrack"],
                )
                packet = data / "inputs" / packets[rec, cam]["filename"]
                shard = data / "data" / sub / (rec + ".tar")
                points = data / "models" / MODELS[obj - 1] / "points.xyz"
                if (
                    sha(shard) != ref["action_sha256"]
                    or sha(points) != ref["model_sha256"]
                    or sha(packet) != a["archive_sha256"]
                    or a["archive_sha256"] != b["archive_sha256"]
                    or a["decoded_inputs_sha256"] != b["decoded_inputs_sha256"]
                ):
                    raise ValueError("input, reference or model changed")
                mesh = np.loadtxt(points)
                center = np.r_[mesh.mean(axis=0), 1.0]
                axis = np.linalg.eigh(np.cov(mesh.T))[1][:, -1]
                refs = []
                with tarfile.open(shard) as arc:
                    slot = yaml.safe_load(arc.extractfile("meta.yml"))["ycb_ids"].index(
                        obj
                    )
                    for i in range(a["frames"]):
                        with np.load(
                            io.BytesIO(
                                arc.extractfile(f"{cam}/labels_{i:06d}.npz").read()
                            )
                        ) as labels:
                            v = labels["pose_y"][slot]
                        refs.append(np.vstack([v, [0, 0, 0, 1]]) if v.any() else None)
                sa = matched_scores(a, row["candidate"], refs, mesh)
                sb = matched_scores(b, ref["bundletrack"], refs, mesh)
                if published:
                    methods = {
                        r["frame"]: (r.get("temporal") or {}).get("method")
                        for r in a.get("pose_checks", [])
                    }
                    forecasts = None
                    if predictions is not None:
                        forecast = pending.pop(f"{sub}/{rec}/{cam}/{obj}.json.gz")
                        if (
                            forecast["input_sha256"] != a["archive_sha256"]
                            or forecast["raw_sha256"]
                            != row["candidate"]["trajectory_sha256"]
                        ):
                            raise ValueError("forecast data or SDK history changed")
                        forecasts = forecast["forecasts"]
                        if set(map(int, forecasts)) != {
                            i for i, v in enumerate(a["poses"]) if v is not None
                        }:
                            raise ValueError("missing published-frame forecast")
                        if a["poses"][0] is not None:
                            forecasts["gauge"] = np.linalg.solve(
                                polar_so3(a["poses"][0]), refs[0]
                            )
                    bearings = None
                    if observations is not None:
                        obs = json.loads(
                            gzip.decompress(
                                (observations / (packet.stem + ".json.gz")).read_bytes()
                            )
                        )
                        if obs["source_sha256"] != a["archive_sha256"]:
                            raise ValueError("different foreground observations")
                        with ZipFile(packet) as z:
                            k = np.asarray(
                                json.loads(z.read("camera.json"))["intrinsics"]
                            )
                        bearings = dict(obs["tracks"][str(obj)]), k
                    groups.append(
                        {
                            "subject": sub,
                            "recording": rec,
                            "camera": cam,
                            "target": obj,
                            "sdk_sha256": row["candidate"]["trajectory_sha256"],
                            "native_sha256": ref["trajectory_sha256"]["bundletrack"],
                            "frames": motion_rows(
                                sa,
                                sb,
                                refs,
                                methods,
                                mesh,
                                center,
                                axis,
                                bearings,
                                forecasts,
                            ),
                        }
                    )
                    continue
                previous = None
                gaps = []
                with ZipFile(packet) as z:
                    for i, (ours, theirs, gt) in enumerate(
                        zip(sa, sb, refs, strict=True)
                    ):
                        if ours is not None:
                            previous = i
                            continue
                        if i == 0 or gt is None:
                            continue
                        mask = (
                            cv2.imdecode(
                                np.frombuffer(z.read(f"seg/{i:06d}.png"), np.uint8), -1
                            )
                            == obj
                        )
                        dep = cv2.imdecode(
                            np.frombuffer(z.read(f"depth/{i:06d}.png"), np.uint8), -1
                        )
                        case = {
                            "frame": i,
                            "previous_sdk": previous,
                            "target_pixels": int(mask.sum()),
                            "measured_pixels": int((mask & (dep > 0)).sum()),
                        }
                        for key, pose in (
                            ("native", theirs),
                            ("last_sdk", None if previous is None else sa[previous]),
                            (
                                "last_reference",
                                None if previous is None else refs[previous],
                            ),
                        ):
                            case[key] = (
                                None
                                if pose is None
                                else measure(
                                    polar_so3(pose), polar_so3(gt), mesh, center, axis
                                )
                            )
                        gaps.append(case)
                groups.append(
                    {
                        "cohort": folder,
                        "subject": sub,
                        "recording": rec,
                        "camera": cam,
                        "target": obj,
                        "sdk_sha256": row["candidate"]["trajectory_sha256"],
                        "native_sha256": ref["trajectory_sha256"]["bundletrack"],
                        "denominator": row["candidate"]["denominator"],
                        "sdk_published": row["candidate"]["published"],
                        "native_published": ref["bundletrack"]["published"],
                        "gaps": gaps,
                    }
                )
    if pending:
        raise ValueError("unexpected forecast streams")
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--observations", type=Path)
    p.add_argument("--published", action="store_true")
    print(json.dumps(score(**vars(p.parse_args())), indent=2, allow_nan=False))
