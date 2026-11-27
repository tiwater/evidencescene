"""Independently score same-host Laval tracking workers against the original Vicon records."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from qualify import default_paths, polar_so3, score
from suite_common import (
    load_laval_reference,
    open_laval_observations,
    sample_mesh_surface_points,
)
from summarize_cloud_suite import ARMS, compare_update_times


def rescore(scene, source, out, arms=ARMS):
    action = default_paths()["laval_root"] / scene
    frames, k = open_laval_observations(action)
    observations = hashlib.sha256(k.tobytes())
    for frame in frames:
        for key in ("rgb", "depth_mm", "mask"):
            observations.update(frame[key])
    truth, mesh = load_laval_reference(action, len(frames))
    vertices = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
    model = hashlib.sha256(mesh.read_bytes()).hexdigest()
    registered = json.loads(
        (
            Path(__file__).parent
            / "receipts/sdk-cuda-edges/laval"
            / scene
            / "score.json"
        ).read_bytes()
    )
    if (
        model != registered["model_sha256"]
        or observations.hexdigest() != registered["decoded_inputs_sha256"]
    ):
        raise ValueError("unregistered model or observations")
    expected_times = [(i + 1) * 33_333_333 for i in range(len(frames))]
    paired, rows, hosts = {}, {}, set()
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        resource = json.loads((source / f"{arm}-resource.json").read_bytes())
        raw = (source / f"{arm}-poses.json").read_bytes()
        if (
            resource["arm"] != arm
            or resource["input_sequence"] != scene
            or resource["mask_mode"] != "sam2"
            or resource["frames"] != len(frames)
            or resource["decoded_inputs_sha256"] != observations.hexdigest()
            or resource["poses_sha256"] != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError(f"incomplete or incorrect trajectory for {scene}/{arm}")
        host = (resource["host_boot_sha256"], resource["gpu"], resource["host_cpu"])
        if not all(host):
            raise ValueError("missing worker environment identity")
        hosts.add(host)
        rows[arm] = json.loads(raw)
        if [r["timestamp_ns"] for r in rows[arm]] != expected_times:
            raise ValueError(f"incorrect frame identities for {scene}/{arm}")
        poses = [
            polar_so3(r["pose"]) if r["status"] == "candidate" else None
            for r in rows[arm]
        ]
        paired[arm] = dict(
            resource=resource,
            trajectory=score(poses, truth, vertices),
            model_sha256=model,
        )
        (out / f"{arm}-poses.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    if len(hosts) != 1:
        raise ValueError("the comparisons span different worker environments")
    result = dict(scene=scene, arms=paired)
    if set(arms) == set(ARMS):
        result["matched_updates"] = compare_update_times(rows)
        (out / "paired-score.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("clock-hard", "clock-full", "cookiejar"))
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    rescore(a.scene, a.source, a.output)
