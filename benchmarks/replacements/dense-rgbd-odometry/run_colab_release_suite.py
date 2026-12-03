"""Resumable Google Colab orchestrator for EvidenceScene v3.1 release benchmarks.

Runs up to four verification tiers on a Colab T4/L4 GPU runtime with Drive-backed
per-item resume checkpoints and exports a single compact receipts tarball for
paper table rendering and final release gating.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))


def _git_head() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(REPO), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _gpu_info() -> dict:
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
            .splitlines()
        )
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            return {
                "name": parts[0],
                "driver": parts[1] if len(parts) > 1 else "",
                "memory_total": parts[2] if len(parts) > 2 else "",
            }
    except Exception:
        pass
    return {"name": "none", "driver": "", "memory_total": ""}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_laval_tier(
    *,
    laval_root: Path,
    out_root: Path,
    device: str,
    run_ablation: bool = True,
) -> dict:
    """Run Laval Vicon 3-sequence verification (volumetric-on and optional volumetric-off)."""
    eval_script = HERE / "eval_laval_release_candidate.py"
    laval_out = out_root / "laval"
    on_dir = laval_out / "volumetric-on"
    on_summary_path = on_dir / "summary.json"
    if not on_summary_path.exists():
        subprocess.run(
            [
                sys.executable,
                str(eval_script),
                "--laval-root",
                str(laval_root),
                "--device",
                device,
                "--out",
                str(on_dir),
            ],
            check=True,
        )
    on_summary = json.loads(on_summary_path.read_text())

    off_summary = None
    if run_ablation:
        off_dir = laval_out / "volumetric-off"
        off_summary_path = off_dir / "summary.json"
        if not off_summary_path.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    "--laval-root",
                    str(laval_root),
                    "--device",
                    device,
                    "--no-volume",
                    "--out",
                    str(off_dir),
                ],
                check=True,
            )
        off_summary = json.loads(off_summary_path.read_text())

    combined = {
        "tier": "laval",
        "git_head": _git_head(),
        "gpu": _gpu_info(),
        "volumetric_on": on_summary,
        "volumetric_off": off_summary,
    }
    laval_out.mkdir(parents=True, exist_ok=True)
    (laval_out / "summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    return combined


def summarize_ycb_scores(records: list[dict]) -> dict:
    """Aggregate per-(sequence, mode) qualify.py scores into equal-sequence means."""
    def timing(record, field):
        return record["candidate"].get(field, record.get(field))

    by_mode: dict[str, dict] = {}
    for mode in ("reference", "generated"):
        subset = [r for r in records if r["mode"] == mode]
        if not subset:
            continue
        sdk_aucs = [r["candidate"]["auc"] for r in subset]
        bt_aucs = [r["bundletrack"]["auc"] for r in subset]
        gates = {r.get("volume_gate", "off") for r in subset}
        if len(gates) != 1:
            raise ValueError("Cannot aggregate different volume gates in the same mask mode")
        p50s = [v for r in subset if (v := timing(r, "update_p50_ms")) is not None]
        p95s = [v for r in subset if (v := timing(r, "update_p95_ms")) is not None]
        by_mode[mode] = {
            "volume_gate": gates.pop(),
            "sequences": len(subset),
            "sdk_mean_auc": float(np.mean(sdk_aucs)),
            "bundletrack_mean_auc": float(np.mean(bt_aucs)),
            "mean_gain_auc": float(np.mean(sdk_aucs) - np.mean(bt_aucs)),
            "wins_auc": int(sum(s > b for s, b in zip(sdk_aucs, bt_aucs, strict=True))),
            "sdk_published": int(sum(r["candidate"]["published"] for r in subset)),
            "bundletrack_published": int(
                sum(r["bundletrack"]["published"] for r in subset)
            ),
            "denominator": int(sum(r["candidate"]["denominator"] for r in subset)),
            "sdk_over90": int(sum(r["candidate"]["over90"] for r in subset)),
            "bundletrack_over90": int(sum(r["bundletrack"]["over90"] for r in subset)),
            "median_p50_ms": float(np.median(p50s)) if p50s else None,
            "median_p95_ms": float(np.median(p95s)) if p95s else None,
            "per_sequence": {
                r["sequence"]: {
                    "sdk_auc": r["candidate"]["auc"],
                    "update_p95_ms": timing(r, "update_p95_ms"),
                    "bundletrack_auc": r["bundletrack"]["auc"],
                    "sdk_published": r["candidate"]["published"],
                    "bundletrack_published": r["bundletrack"]["published"],
                    "denominator": r["candidate"]["denominator"],
                    "sdk_over90": r["candidate"]["over90"],
                    "bundletrack_over90": r["bundletrack"]["over90"],
                }
                for r in subset
            },
        }
    return {
        "tier": "ycb",
        "git_head": _git_head(),
        "gpu": _gpu_info(),
        "modes": by_mode,
    }


def run_ycb_tier(
    *,
    pose_cache: Path,
    work_dir: Path,
    out_root: Path,
    device: str,
) -> dict:
    """Replay all 9 YCB-InEOAT sequences under reference and generated SAM2 masks."""
    manifest_path = pose_cache / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing YCB pose-cache manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    stage = work_dir / "ycb-stage"
    stage.mkdir(parents=True, exist_ok=True)
    for seq, archive_name in manifest["sequences"].items():
        marker = stage / f".extracted-{seq}"
        if not marker.exists():
            archive_path = pose_cache / archive_name
            with ZipFile(archive_path) as zf:
                zf.extractall(stage)
            marker.write_text(archive_name)

    env = dict(
        os.environ,
        PYTHONPATH=str(REPO),
        EVIDENCESCENE_RUN_CACHE_ROOT=str(stage / "cache"),
        EVIDENCESCENE_YCB_ROOT=str(stage / "ycb"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    qualify = HERE / "qualify.py"
    ycb_out = out_root / "ycb"
    records = []
    for seq in sorted(manifest["sequences"]):
        for mode in ("reference", "generated"):
            dest = ycb_out / seq / mode
            score_path = dest / "score.json"
            if not score_path.is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(qualify),
                        seq,
                        mode,
                        str(dest),
                        "--sdk",
                        "--edges",
                        "--device",
                        device,
                    ],
                    env=env,
                    check=True,
                )
            sc = json.loads(score_path.read_text())
            sc["sequence"] = seq
            sc["mode"] = mode
            records.append(sc)
            print(
                f"YCB {seq:28s} {mode:9s} | "
                f"SDK={sc['candidate']['auc']:.5f} vs BT={sc['bundletrack']['auc']:.5f}"
            )
    summary = summarize_ycb_scores(records)
    ycb_out.mkdir(parents=True, exist_ok=True)
    (ycb_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_sdk_on_observation_packets(
    *,
    tier_name: str,
    packet_dir: Path,
    out_root: Path,
    device: str,
    max_packets: int | None = None,
) -> dict:
    """Resumably run the pure-sensor release SDK on staged observation ZIP packets.

    Each packet ZIP is expected to contain ``camera.json`` (with ``frames``,
    ``intrinsics``, ``object_ids``) plus per-frame RGB/depth/mask entries matching
    ``replay_dex_observations.py`` / ``publication_pair.py``. Completed target
    trajectories are persisted atomically as ``<packet_sha>/<target>/sdk-cuda.json.gz``
    so Colab disconnects resume cleanly without losing completed clips.
    """
    from evidencescene.primitives.bundletrack_live_input import (
        RegisteredBundleTrackInput,
    )
    from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend
    import cv2

    packets = sorted(packet_dir.glob("*.zip"))
    if max_packets is not None:
        packets = packets[:max_packets]
    if not packets:
        raise FileNotFoundError(f"No observation packet ZIPs found in {packet_dir}")

    tier_out = out_root / tier_name
    tier_out.mkdir(parents=True, exist_ok=True)
    gpu = _gpu_info()
    head = _git_head()
    completed_targets = 0
    total_targets = 0
    for packet in packets:
        packet_sha = _sha256_file(packet)
        with ZipFile(packet) as zf:
            camera = json.loads(zf.read("camera.json"))
            k = np.asarray(camera["intrinsics"], dtype=np.float64)
            object_ids = list(camera["object_ids"])
            n_frames = int(camera["frames"])
            total_targets += len(object_ids)

            for target in object_ids:
                target_dir = tier_out / packet_sha / str(target)
                out_file = target_dir / f"sdk-{device}.json.gz"
                if out_file.is_file():
                    completed_targets += 1
                    continue
                target_dir.mkdir(parents=True, exist_ok=True)
                cv2.setNumThreads(1)
                cv2.setRNGSeed(0)
                backend = MultiviewRgbdBackend(
                    edge_refinement=True, volumetric_anchor=True, device=device
                )
                digest = hashlib.sha256(k.tobytes())
                poses = []
                update_ms = []
                t0 = perf_counter()
                try:
                    for i in range(n_frames):
                        rgb_bytes = zf.read(f"color/{i:06d}.jpg")
                        depth_bytes = zf.read(f"depth/{i:06d}.png")
                        mask_name = f"masks/{target}/{i:06d}.png"
                        rgb = cv2.cvtColor(
                            cv2.imdecode(
                                np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR
                            ),
                            cv2.COLOR_BGR2RGB,
                        )
                        depth_mm = cv2.imdecode(
                            np.frombuffer(depth_bytes, np.uint8), cv2.IMREAD_UNCHANGED
                        )
                        if mask_name in zf.namelist():
                            mask = (
                                cv2.imdecode(
                                    np.frombuffer(zf.read(mask_name), np.uint8),
                                    cv2.IMREAD_GRAYSCALE,
                                )
                                > 0
                            ).astype(np.uint8)
                        else:
                            mask = np.zeros(depth_mm.shape, dtype=np.uint8)
                        for arr in (rgb, depth_mm, mask):
                            digest.update(arr)
                        ts = (i + 1) * 33_333_333
                        obs = RegisteredBundleTrackInput(
                            (tier_name, packet.stem, "cam", "v1", "color", "rgbd", str(target)),
                            ts,
                            ts,
                            rgb,
                            depth_mm,
                            mask,
                            k,
                            f"{tier_name}:{packet_sha[:12]}:{target}:{i:06d}",
                            _take_ownership=True,
                        )
                        ts_start = perf_counter()
                        row = backend.track_registered(obs)
                        update_ms.append(1000.0 * (perf_counter() - ts_start))
                        poses.append(row["camera_from_object"])
                finally:
                    backend.close()
                elapsed = perf_counter() - t0
                payload = {
                    "backend": f"sdk-{device}",
                    "git_head": head,
                    "gpu": gpu,
                    "packet": packet.name,
                    "archive_sha256": packet_sha,
                    "target": target,
                    "frames": n_frames,
                    "decoded_inputs_sha256": digest.hexdigest(),
                    "stream_elapsed_s": elapsed,
                    "update_ms": update_ms,
                    "poses": poses,
                }
                tmp = out_file.with_suffix(".tmp")
                with gzip.open(tmp, "wt") as gz:
                    json.dump(payload, gz)
                tmp.replace(out_file)
                completed_targets += 1

    progress = {
        "tier": tier_name,
        "git_head": head,
        "gpu": gpu,
        "packets": len(packets),
        "completed_targets": completed_targets,
        "total_targets": total_targets,
        "complete": completed_targets == total_targets,
    }
    (tier_out / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
    return progress


def export_receipts_bundle(out_root: Path, bundle_path: Path) -> Path:
    """Pack all JSON summaries and scorecards (without large raw frames) into a tarball."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "platform": platform.platform(),
        "gpu": _gpu_info(),
        "files": {},
    }
    included: list[Path] = []
    for path in sorted(out_root.rglob("*.json")):
        rel = path.relative_to(out_root).as_posix()
        manifest["files"][rel] = _sha256_file(path)
        included.append(path)

    manifest_file = out_root / "receipts-manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(manifest_file, arcname="receipts-manifest.json")
        for path in included:
            tar.add(path, arcname=path.relative_to(out_root).as_posix())
    return bundle_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=("laval", "ycb", "ycbm-reserved", "dex-s0"),
        default=["laval"],
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/content/work"))
    parser.add_argument("--laval-root", type=Path, default=Path("/content/laval"))
    parser.add_argument(
        "--pose-cache",
        type=Path,
        default=Path("/content/drive/MyDrive/EvidenceScene/pose-cache"),
    )
    parser.add_argument(
        "--ycbm-packets",
        type=Path,
        default=Path("/content/drive/MyDrive/EvidenceScene/holdout/ycbm-reserved-packets"),
    )
    parser.add_argument(
        "--dex-packets",
        type=Path,
        default=Path("/content/drive/MyDrive/EvidenceScene/holdout/dex-s0-observations"),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--export-bundle", type=Path, default=None)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if "laval" in args.tiers:
        run_laval_tier(
            laval_root=args.laval_root,
            out_root=args.out,
            device=args.device,
            run_ablation=not args.no_ablation,
        )
    if "ycb" in args.tiers:
        run_ycb_tier(
            pose_cache=args.pose_cache,
            work_dir=args.work,
            out_root=args.out,
            device=args.device,
        )
    if "ycbm-reserved" in args.tiers:
        run_sdk_on_observation_packets(
            tier_name="ycbm-reserved",
            packet_dir=args.ycbm_packets,
            out_root=args.out,
            device=args.device,
        )
    if "dex-s0" in args.tiers:
        run_sdk_on_observation_packets(
            tier_name="dex-s0",
            packet_dir=args.dex_packets,
            out_root=args.out,
            device=args.device,
        )
    if args.export_bundle is not None:
        bundle = export_receipts_bundle(args.out, args.export_bundle)
        print(f"Exported receipts bundle: {bundle} (sha256={_sha256_file(bundle)})")


if __name__ == "__main__":
    main()
