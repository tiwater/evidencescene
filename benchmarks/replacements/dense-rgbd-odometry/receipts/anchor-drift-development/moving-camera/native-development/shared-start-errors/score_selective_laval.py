"""Verify paired online camera-query measurements and rescore both streams against Laval Vicon."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from verify_laval import HERE, default_paths, load_laval_reference, sample_mesh_surface_points
from audit_development_poses import independent_score
from audit_local_sdk_identity import expected_sources


def compare(folder):
    revs = {"published-gauge-continuity":"cf6dd35", "selective-camera-observation":"4f0718f"}
    paths = default_paths()
    bench = HERE.parents[4]
    repo = bench.parents[2]
    results = {}
    for name in ("cookiejar", "clock-hard", "clock-full"):
        packets = {}
        ref_score = json.loads((HERE/"laval"/name/"score.json").read_bytes())
        n = ref_score["candidate"]["denominator"] + 1
        refs, mesh = load_laval_reference(paths["laval_root"]/name,n)
        vertices = sample_mesh_surface_points(mesh,num_samples=100_000,seed=17)
        by_arm = {}
        for arm, short in revs.items():
            file = folder/name/(arm+".json.gz")
            x = json.loads(gzip.decompress(file.read_bytes()))
            rev = subprocess.check_output(["git","-C",str(repo),"rev-parse",short],text=True).strip()
            harness = bench/"replay_dex_observations.py"
            identities = expected_sources(repo,rev,harness)
            identities[harness.name] = hashlib.sha256(subprocess.check_output(
                ["git","-C",str(repo),"show",f"{rev}:{harness.relative_to(repo)}"])).hexdigest()
            if x["revision"]!=rev or x["implementation"]["python_sources"]!=identities:
                raise ValueError("worker source mismatch")
            if (x["scene"]!=name or len(x["rows"])!=n or x["decoded_inputs_sha256"]!=ref_score["decoded_inputs_sha256"]
                or not x["gpu_usage"]["gpu_samples"]):
                raise ValueError("recording, observation stream or resource measurement mismatch")
            poses = [r["pose"] for r in x["rows"]]
            score = independent_score(poses, refs, vertices)
            skipped = []
            for i,r in enumerate(x["rows"]):
                check = r["check"]
                if check is None:
                    continue
                if (r["pose"] is None or i%8==0 or check["target_frame_index"]!=i
                    or check["source_frame_index"]>=i
                    or any(check[f]["score"]<=.5 or check[f]["rival_margin"]<=.06 for f in ("fit","validation"))):
                    raise ValueError("invalid shortcut evidence")
                skipped.append(i)
            p50,p95 = np.percentile([r["update_ms"] for r in x["rows"][1:]],[50,95])
            packets[arm] = x
            by_arm[arm] = dict(trajectory_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                               frames=n, skipped=skipped, score=score, update_p50_ms=p50,update_p95_ms=p95,
                               cold_start_s=x["first_output_s"], stream_s=x["stream_elapsed_s"], fps=n/x["stream_elapsed_s"],
                               peak_rss_kib=x["peak_rss_kib"], sampled_gpu_peak_mib=x["gpu_usage"]["sampled_gpu_peak_mib"])
        a,b = packets.values()
        if any(a[k]!=b[k] for k in ("boot_sha256","gpu","decoded_inputs_sha256")):
            raise ValueError("unmatched hardware or inputs")
        if any(a["implementation"].get(k)!=b["implementation"].get(k) for k in ("libraries","metric_depth_prior","hand_landmarker","optical_flow")):
            raise ValueError("unmatched environment")
        def bits(p):
            return None if p is None else np.asarray(p,"<f8").tobytes()
        changed = [i for i,(p,q) in enumerate(zip(a["rows"],b["rows"],strict=True)) if bits(p["pose"])!=bits(q["pose"])]
        results[name]=dict(gpu=a["gpu"],boot_sha256=a["boot_sha256"],native=ref_score["bundletrack"],
                           changed_poses=changed,arms=by_arm)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    print(json.dumps(compare(**vars(p.parse_args())),indent=2,allow_nan=False))
