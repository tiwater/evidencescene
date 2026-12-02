"""Check registered GPU worker identity, causal evidence and raw trajectories before scoring."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from score_target import HERE, score
from audit_local_sdk_identity import expected_sources


def sha(data):
    return hashlib.sha256(data).hexdigest()


def score_registered(cache, models, packet, revision):
    repo = HERE.parents[7]
    bench = HERE.parents[4]
    raw = json.loads(gzip.decompress(packet.read_bytes()))
    scene, target = raw["scene"], raw["object"]
    prior = json.loads((HERE.parent / "scores.json").read_bytes())
    entry, = (x for x in prior["tracks"] if (x["scene"], x["object"]) == (scene, target))
    archive = HERE.parents[1] / "first-metric-link/bearing-only-parent" / scene / "trajectories.tar.gz"
    with tarfile.open(archive) as packed:
        original = packed.extractfile(f"candidate/{scene}/{target}.json.gz").read()
    if sha(original) != entry["candidate_sha256"]:
        raise ValueError("parent trajectory differs from the audited development record")
    parent = json.loads(gzip.decompress(original))
    for key in ("scene", "object", "first_visible", "frames", "gpu", "host_boot_sha256",
                "decoded_inputs_sha256", "initial_geometry_evidence", "backend"):
        if raw[key] != parent[key]:
            raise ValueError(f"mismatched input, worker or device: {key}")
    worker = raw["implementation"]
    harness = bench / "replay_dex_observations.py"
    expected = expected_sources(repo, revision, harness)
    expected[harness.name] = sha(subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{revision}:{harness.relative_to(repo)}"]))
    if (worker["python_sources"] != expected or raw["backend"] != "sdk-cuda"
            or worker["metric_depth_prior"] != parent["implementation"]["metric_depth_prior"]
            or worker["libraries"] != parent["implementation"]["libraries"]):
        raise ValueError("SDK fingerprint, model weights or installed runtime differed")
    methods = {"camera_path_verified_by_measured_target_surface",
               "continuous_camera_path_verified_by_measured_target_surface"}
    verified = {}
    for check in raw["pose_checks"]:
        ev = check["temporal"]
        if not ev or ev.get("method") not in methods:
            continue
        frame = check["frame"]
        source = ev["source_frame_index"]
        valid = (0 <= source < frame < raw["frames"] and parent["poses"][source] is not None
                 and parent["poses"][frame] is None and raw["poses"][frame] is not None
                 and ev["camera_edges"] > 0 and 0 <= ev["root_frame_index"] < frame
                 and frame not in verified)
        for key in ("path_sha256", "source_hash", "target_hash"):
            valid = valid and bool(re.fullmatch(r"[a-f0-9]{64}", ev[key]))
        for fold in ("fit", "validation"):
            valid = valid and ev[fold]["score"] > .5 and ev[fold]["rival_margin"] > .06
        if not valid:
            raise ValueError(f"invalid causal surface evidence at frame {frame}")
        verified[frame] = source
    gains = {i for i, (old, new) in enumerate(zip(parent["poses"], raw["poses"], strict=True))
             if old is None and new is not None}
    if gains != verified.keys() or len(raw["poses"]) != raw["frames"]:
        raise ValueError("incomplete surface provenance")
    packet_for_scorer = dict(scene=scene, object=target, poses=raw["poses"],
                             rows=[dict(frame=i, selected=s) for i, s in verified.items()],
                             parent_pose_sha256=sha(original), decoded_inputs_sha256=raw["decoded_inputs_sha256"])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "verified-poses.json.gz"
        path.write_bytes(gzip.compress(json.dumps(packet_for_scorer, allow_nan=False).encode(), mtime=0))
        result = score(cache, models, path)
    del result["packet_sha256"]
    result.update(revision=revision, registered_sdk_sha256=sha(packet.read_bytes()),
                  parent_sha256=sha(original), decoded_inputs_sha256=raw["decoded_inputs_sha256"])
    for name, stream in (("parent_resources", parent), ("trial_resources", raw)):
        post = np.asarray(stream["update_ms"][1:], dtype=float)
        if len(post) != raw["frames"] - 1 or not np.isfinite(post).all() or min(post) <= 0:
            raise ValueError("incomplete per-frame timing")
        result[name] = {k: stream[k] for k in ("gpu", "gpu_usage", "stream_elapsed_s", "peak_rss_kib")}
        result[name].update(update_p50_ms=float(np.median(post)), update_p95_ms=float(np.percentile(post, 95)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "models", "packet"):
        parser.add_argument(key, type=Path)
    parser.add_argument("revision")
    print(json.dumps(score_registered(**vars(parser.parse_args())), indent=2, allow_nan=False))
