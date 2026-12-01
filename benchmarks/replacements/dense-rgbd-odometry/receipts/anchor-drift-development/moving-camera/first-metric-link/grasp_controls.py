"""Test a stationary-scene hypothesis against real independently moving foreground objects."""

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from flow_links import TargetView, estimate, load_model
from measure_links import LAGS, movement_error

HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]
sys.path.insert(0, str(DEV / "depth-intervention"))
from prepare import sha, decode_grid
from transfer_reentry import COHORTS


def read_view(archive, k, i, target, with_frame=False):
    stem = f"{i:06d}"
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(archive.read(f"rgb/{stem}.jpg"), np.uint8),
                                    cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depth = decode_grid(archive, "depth", stem)
    mask = decode_grid(archive, "seg", stem) == target
    h = hashlib.sha256(k.tobytes())
    for array in (rgb, depth, mask):
        h.update(array)
    frame = SimpleNamespace(color_rgb=rgb, depth_mm=depth, mask=mask, evidence_hash=h.hexdigest())
    view = TargetView.read(frame, i, None)
    return (view, frame) if with_frame else view


def run(cache, weights, measured_sampling=False):
    cv2.setNumThreads(1)
    model = load_model(weights)
    output = []
    for suffix, folder in COHORTS.items():
        data = cache / folder
        receipt = DEV / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        packets = {(r["session"], r["camera"]): r
                   for r in json.loads((data / "plan.json").read_bytes())}
        native_path = json.loads((receipt / "archived-native-accuracy.json").read_bytes())["native_receipt"]
        native = {(r["subject"],r["session"],r["camera"],r["target"]): r
                  for r in json.loads((receipt.parent / native_path / "rows.json").read_bytes())}
        with tarfile.open(receipt / "candidate-tracks.tar.gz") as saved:
            for entry in json.loads((receipt / "summary.json").read_bytes())["rows"]:
                if not entry["grasped"]:
                    continue
                sub, rec, cam, obj = key = tuple(entry[k] for k in ("subject","session","camera","target"))
                if sub not in ("20200709-subject-01", "20200813-subject-02"):
                    raise ValueError("unexpected subject")
                raw = json.loads(gzip.decompress(saved.extractfile(f"{sub}/{rec}/{cam}/{obj}.json.gz").read()))
                zpath = data / "inputs" / packets[rec,cam]["filename"]
                tpath = data / "data" / sub / (rec + ".tar")
                if sha(zpath) != raw["archive_sha256"] or sha(tpath) != native[key]["action_sha256"]:
                    raise ValueError("changed inputs")
                results = []
                with ZipFile(zpath) as z, tarfile.open(tpath) as t:
                    k = np.asarray(json.loads(z.read("camera.json"))["intrinsics"], dtype=np.float64)
                    slot = yaml.safe_load(t.extractfile("meta.yml"))["ycb_ids"].index(obj)
                    for i in range(0,raw["frames"],12):
                        view = read_view(z,k,i,obj)
                        for lag in LAGS:
                            j = i + lag
                            if j >= raw["frames"]:
                                continue
                            dest, frame = read_view(z,k,j,obj,with_frame=True)
                            fit = estimate(view,dest,np.eye(4),model,k,frame if measured_sampling else None)
                            truth = []
                            for ix in (i,j):
                                with np.load(io.BytesIO(t.extractfile(f"{cam}/labels_{ix:06d}.npz").read())) as lab:
                                    value = lab["pose_y"][slot]
                                if value.any():
                                    truth.append(np.vstack((value,[0,0,0,1])))
                            error = movement_error(np.eye(4), *truth) if len(truth) == 2 else None
                            results.append(dict(first=i,current=j,stationary_error=error,
                                                checked=bool(fit.get("background_verified")),cells=fit.get("cells")))
                output.append(dict(key=key,packet=raw["archive_sha256"],truth=native[key]["action_sha256"],frames=results))
    if len(output) != 48:
        raise ValueError("incomplete grasp roster")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--measured-sampling", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), allow_nan=False, separators=(",",":")))
