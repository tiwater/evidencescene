"""Compare archived developmental GPU outputs on identical independently decoded YCB-M observations."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import tarfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT.parents[1]
sys.path.insert(0, str(BENCH))
from audit_local_sdk_identity import expected_sources
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references
from ycbm_validation import observation_identities


def read(p):
    return json.loads(p.read_bytes())


def score(cache, models, sdk_dir=None, panel=None):
    repo = BENCH.parents[2]
    native_dir = ROOT / "matched-t4/integrated-all-open"
    if (sdk_dir is None) != (panel is None):
        raise ValueError("specify the archived SDK directory and matching panel together")
    if sdk_dir is None:
        sdk_dir = ROOT / "moving-camera/first-metric-link/bearing-only-parent"
        panel = sdk_dir.parent / "bearing-only-panel.json"
    origins = ("spatial", "metric", "rotation", "link", "prior")
    scenes = sorted(p.name for p in sdk_dir.iterdir() if p.is_dir() and (p / "scores.json").exists())
    split = read(BENCH/"receipts/ycbm-scene-split.json")
    if len(scenes) != 10 or not set(scenes) <= set(split["partitions"]["development"]):
        raise ValueError("unexpected opened recordings")
    sdk_revision = read(panel)["candidate"]
    worker = expected_sources(repo, sdk_revision, BENCH/"replay_dex_observations.py")
    file = BENCH.relative_to(repo)/"replay_dex_observations.py"
    worker[file.name] = hashlib.sha256(subprocess.check_output(["git","-C",str(repo),"show",f"{sdk_revision}:{file}"])).hexdigest()
    native_lock = read(BENCH/"receipts/publication-e88bf9c/workers.json")["workers"]["bundletrack"]["native"]
    sdk_metrics = {scene: {r["object"]:r for r in read(sdk_dir/scene/"scores.json")} for scene in scenes}
    names = {k for rows in sdk_metrics.values() for k,r in rows.items() if r.get("model_sha256")}
    meshes = read_meshes(models, names)
    records = []
    devices = {"control":set(),"candidate":set()}
    for scene in scenes:
        paths = [cache/(group+"-transfer")/"data" for group in origins]
        data, = [p for p in paths if (p/"inputs"/scene).is_dir()]
        frames = split["frame_counts"][scene]
        observations = observation_identities(data/"inputs"/scene, frames)
        truth = read_references(data/"truth"/scene, frames)
        sdk_rows = sdk_metrics[scene]
        native_rows = {r["object"]:r for r in read(native_dir/scene/"paired-score.json")}
        if observations.keys() != sdk_rows.keys() or observations.keys() != native_rows.keys():
            raise ValueError("incomplete target roster")
        with ExitStack() as stack:
            native = stack.enter_context(tarfile.open(native_dir/scene/"control-tracks.tar.gz"))
            sdk = stack.enter_context(tarfile.open(sdk_dir/scene/"trajectories.tar.gz"))
            for name, (first, image_hash) in observations.items():
                rows = {"control":native_rows[name], "candidate":sdk_rows[name]}
                poses = {}
                record = dict(scene=scene, object=name, first_visible=first, decoded_inputs_sha256=image_hash)
                for arm, archive, path, backend in (("control",native,name+".json.gz","bundletrack"),
                                      ("candidate",sdk,f"candidate/{scene}/{name}.json.gz","sdk-cuda")):
                    blob = archive.extractfile(path).read()
                    digest = hashlib.sha256(blob).hexdigest()
                    if digest != rows[arm][arm+"_sha256"]:
                        raise ValueError("trajectory hash mismatch")
                    raw = json.loads(gzip.decompress(blob))
                    if (raw["scene"], raw["object"], raw["frames"], len(raw["poses"]), raw["backend"],
                        raw["first_visible"], raw["decoded_inputs_sha256"]) != (scene,name,frames,frames,backend,first,image_hash):
                        raise ValueError("trajectory/input mismatch")
                    record[arm+"_sha256"] = digest
                    poses[arm] = raw["poses"]
                    if first is not None:
                        devices[arm].add(raw["gpu"]["name"])
                        impl = raw["implementation"]
                        if (impl["backend"] != backend or
                            (arm == "control" and impl["native"] != native_lock) or
                            (arm == "candidate" and impl["python_sources"] != worker)):
                            raise ValueError("unexpected worker implementation")
                records.append(record)
                if first is None:
                    record["status"] = "never_visible"
                    continue
                if truth[name][first] is None:
                    record["status"] = "missing_initial_reference"
                    continue
                mesh, digest = meshes[name]
                if any(r["model_sha256"] != digest for r in rows.values()):
                    raise ValueError("inconsistent scoring mesh")
                record["model_sha256"] = digest
                record.update(compare_track(poses, truth[name], first, mesh))
                for arm, metrics in record["primary"].items():
                    previous = rows[arm][arm]
                    if any(not np.isclose(v,previous[k],atol=1e-9,rtol=0) for k,v in metrics.items()):
                        raise ValueError("primary score changed")
                record["first_returned"] = {a:next((i for i,x in enumerate(pp) if x is not None), None)
                                            for a,pp in poses.items()}
    result = dict(sdk_revision=sdk_revision, devices={k:sorted(v) for k,v in devices.items()},
                  registered=len(records), tracks=records)
    for alignment in ("primary","common"):
        pairs = [(r["scene"],r["scene"],r[alignment]["control"],r[alignment]["candidate"])
                 for r in records if alignment in r]
        result[alignment] = publication_comparison(pairs, [(s,s) for s in scenes])
        result[alignment].pop("passes_accuracy_and_reliability_gates",None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--sdk-dir", type=Path)
    p.add_argument("--panel", type=Path)
    print(json.dumps(score(**vars(p.parse_args())), indent=2, allow_nan=False))
