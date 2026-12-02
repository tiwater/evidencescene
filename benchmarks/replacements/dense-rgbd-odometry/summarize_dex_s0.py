"""Verify coverage and aggregate a complete fixed-implementation DexYCB s0 tracking comparison."""

import argparse
import json
import tarfile
from pathlib import Path
from statistics import mean, median

import yaml

from publication_comparison import publication_comparison, stream_performance
from frozen_pose_workers import identity_digest, verify_row
from cache_dex_s0 import CAMERAS, SUBJECTS, digest

ARMS = ("sdk-cuda", "bundletrack")


def summarize(cache, scores, frozen_workers=None):
    expected = set()
    rows = []
    versions = {}
    meshes = {}
    boots = set()
    gpu_models = set()
    clips = set()
    for subject in SUBJECTS:
        folder = cache / subject
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (
            manifest["source"]["subject"] != subject
            or manifest["source"]["drive_id"] != SUBJECTS[subject]
            or len(manifest["sessions"]) != 20
            or tuple(manifest["cameras"]) != CAMERAS
        ):
            raise ValueError(f"incomplete registered s0 subject {subject}")
        for session, meta in manifest["sessions"].items():
            shard = folder / (session + ".tar")
            if digest(shard) != meta["shard_sha256"]:
                raise ValueError(f"changed source shard {shard}")
            with tarfile.open(shard, "r:") as archive:
                action = yaml.safe_load(archive.extractfile("meta.yml"))
            if action["num_frames"] != meta["frames"] or set(action["serials"]) != set(
                CAMERAS
            ):
                raise ValueError(f"invalid action metadata for {session}")
            for camera in CAMERAS:
                clips.add((subject, session, camera))
                for target in action["ycb_ids"]:
                    path = scores / subject / session / camera / f"{target}.json"
                    expected.add(path)
                    row = json.loads(path.read_bytes())
                    if (
                        row["session"],
                        row["camera"],
                        row["target"],
                        row["frames"],
                        row["action_sha256"],
                    ) != (
                        session,
                        camera,
                        target,
                        meta["frames"],
                        meta["shard_sha256"],
                    ):
                        raise ValueError(f"score does not match registered clip {path}")
                    if row["grasp_target"] != (
                        action["ycb_ids"][action["ycb_grasp_ind"]] == target
                    ):
                        raise ValueError(f"grasp target mismatch at {path}")
                    if (
                        set(row["implementation_sha256"]) != set(ARMS)
                        or not row.get("host_boot_sha256")
                        or not row.get("observation_sha256")
                    ):
                        raise ValueError(f"missing paired replay identity at {path}")
                    if frozen_workers is not None:
                        verify_row(frozen_workers, row)
                    boots.add(row["host_boot_sha256"])
                    gpu_models.add((row["gpu"]["name"], row["gpu"]["driver"]))
                    model = row["model_sha256"]
                    if not model or meshes.setdefault(target, model) != model:
                        raise ValueError(f"inconsistent scoring model at {path}")
                    for arm in ARMS:
                        if row["runtime"][arm]["postinitial_calls"] != row["frames"] - 1:
                            raise ValueError(f"incomplete runtime coverage at {path}")
                        version = row["implementation_sha256"][arm]
                        if not version or versions.setdefault(arm, version) != version:
                            raise ValueError(
                                f"mixed or missing {arm} implementation at {path}"
                            )
                    annotated = row["annotated_after_initial"]
                    if not 0 <= annotated < row["frames"] or row[
                        "missing_reference"
                    ] != row["frames"] - annotated - (
                        row["status"] != "missing_initial_reference"
                    ):
                        raise ValueError(f"reference coverage mismatch at {path}")
                    if row["status"] == "scored":
                        for arm in ARMS:
                            a = row[arm]
                            if not (
                                a["denominator"] == annotated > 0
                                and 0 <= a["over90"] <= a["published"] <= annotated
                                and 0 <= a["auc"] <= a["published"] / annotated + 1e-12
                            ):
                                raise ValueError(
                                    f"invalid scored frame count or AUC at {path}"
                                )
                    elif row["status"] not in (
                        "missing_initial_reference",
                        "no_postinitial_reference",
                    ) or (row["status"] == "no_postinitial_reference" and annotated):
                        raise ValueError(f"unexpected reference status at {path}")
                    row["subject"] = subject
                    rows.append(row)
    if set(scores.rglob("*.json")) != expected:
        raise ValueError("unexpected extra score files")
    totals = {}
    for subset in ("all", "grasped"):
        included = [r for r in rows if subset == "all" or r["grasp_target"]]
        measured = [r for r in included if r["status"] == "scored"]
        n = sum(r["annotated_after_initial"] for r in measured)
        stats = {}
        for arm in ARMS:
            runtime = [r["runtime"][arm] for r in included]
            updates = [r for r in runtime if r["postinitial_calls"]]
            stats[arm] = dict(
                max_sampled_gpu_peak_mib=max(r["sampled_gpu_peak_mib"] for r in runtime),
                postinitial_calls=sum(r["postinitial_calls"] for r in runtime),
                median_track_update_p50_ms=median(r["update_p50_ms"] for r in updates) if updates else None,
                median_track_update_p95_ms=median(r["update_p95_ms"] for r in updates) if updates else None,
                max_process_peak_rss_kib=max(r["peak_rss_kib"] for r in runtime),
                end_to_end=stream_performance(runtime, sum(r[arm]["published"] for r in measured)),
                denominator=n,
                published=sum(r[arm]["published"] for r in measured),
                over90=sum(r[arm]["over90"] for r in measured),
                track_mean_auc=mean(r[arm]["auc"] for r in measured) if n else None,
                frame_mean_auc=sum(
                    r[arm]["auc"] * r[arm]["denominator"] for r in measured
                )
                / n
                if n
                else None,
            )
        totals[subset] = dict(
            registered_tracks=len(included),
            scored_tracks=len(measured),
            arms=stats,
            missing_initial_reference_tracks=sum(
                r["status"] == "missing_initial_reference" for r in included
            ),
            no_postinitial_reference_tracks=sum(
                r["status"] == "no_postinitial_reference" for r in included
            ),
            annotated_frames_without_initial_reference=sum(
                r["annotated_after_initial"]
                for r in included
                if r["status"] == "missing_initial_reference"
            ),
        )
    result = dict(
        camera_clips=len(clips),
        gpu_models_and_drivers=sorted(gpu_models),
        host_boot_sha256=sorted(boots),
        per_gpu_end_to_end={
            name + " / driver " + driver: {
                arm: stream_performance(
                    [r["runtime"][arm] for r in rows if (r["gpu"]["name"], r["gpu"]["driver"]) == (name, driver)],
                    sum(r[arm]["published"] for r in rows if r["status"] == "scored"
                        and (r["gpu"]["name"], r["gpu"]["driver"]) == (name, driver)),
                )
                for arm in ARMS
            } for name, driver in sorted(gpu_models)
        },
        implementations=versions,
        publication_comparison=publication_comparison(
            ((r["subject"], r["session"], r["bundletrack"], r["sdk-cuda"])
             for r in rows if r["status"] == "scored"),
            {(subject, session) for subject, session, _ in clips},
        ),
        totals=totals,
    )
    if frozen_workers is not None:
        result["frozen_workers_sha256"] = identity_digest(frozen_workers)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("--frozen-workers", type=Path, help="verify all worker identities against the preregistered JSON lock")
    args = p.parse_args()
    lock = json.loads(args.frozen_workers.read_bytes()) if args.frozen_workers else None
    print(json.dumps(summarize(args.cache, args.scores, lock), indent=2, allow_nan=False))
