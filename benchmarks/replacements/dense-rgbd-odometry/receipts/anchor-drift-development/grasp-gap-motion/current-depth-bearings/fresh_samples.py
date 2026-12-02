"""Trace each presently measured ray back to three previously published views on opened DexYCB tracks."""

import argparse
import gzip
import hashlib
import json
import sys
import tarfile
from collections import deque
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from replay import HERE, propose

FLOW = HERE.parents[1] / "moving-camera/first-metric-link"
sys.path.insert(0, str(FLOW))
from grasp_controls import read_view
from transfer_reentry import COHORTS
from evidencescene.tracking._context_rgbd_flow import load_model
from evidencescene.tracking._foreground_flow_gauge import measured_seeds
from evidencescene.tracking._temporal_bearing_recovery import tracked_points


def recover(packet, poses, target, k, model, all_anchors):
    anchors = deque(maxlen=12)
    result = {}
    for i, pose in enumerate(poses):
        while anchors and i - anchors[0][0] > 64:
            anchors.popleft()
        view, frame = read_view(packet, k, i, target, with_frame=True)
        if pose is not None:
            if view is not None:
                anchors.append((i, view, np.asarray(pose)))
            continue
        if len(anchors) < 3 or view is None:
            result[i] = dict(
                stage="few_reference_views",
                reference_views=len(anchors),
                visible=view is not None,
            )
            continue
        seeds, values = measured_seeds(view, frame)
        if len(seeds) < 12:
            result[i] = dict(stage="few_current_ranges")
            continue
        keys = np.arange(len(seeds))
        history = []
        selected = (
            anchors
            if all_anchors
            else (anchors[0], anchors[len(anchors) // 2], anchors[-1])
        )
        for j, anchor, previous_pose in selected:
            pixels, ok = tracked_points(view, anchor, seeds, model)
            history.append((j, keys[ok], anchor.sample(pixels[ok]), previous_pose))
        result[i] = dict(
            propose(history, keys, values, k),
            seed_count=len(seeds),
            matched_per_anchor=[[j, len(ids)] for j, ids, _, _ in history],
        )
    return result


def run(cache, weights, all_anchors=False):
    cv2.setNumThreads(1)
    model = load_model(weights)
    output = []
    for suffix, folder in COHORTS.items():
        root = cache / folder
        receipt = (
            HERE.parents[1] / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        )
        expected = {
            (r["subject"], r["session"], r["camera"], r["target"]): r["candidate"][
                "trajectory_sha256"
            ]
            for r in json.loads((receipt / "summary.json").read_bytes())["rows"]
        }
        with tarfile.open(receipt / "candidate-tracks.tar.gz") as archive:
            for clip in json.loads((root / "plan.json").read_bytes()):
                sub, rec, cam = (clip[k] for k in ("subject", "session", "camera"))
                if sub not in ("20200709-subject-01", "20200813-subject-02"):
                    raise ValueError("requires opened DexYCB development subjects")
                path = root / "inputs" / clip["filename"]
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with ZipFile(path) as packet:
                    k = np.array(json.loads(packet.read("camera.json"))["intrinsics"])
                    for target in clip["objects"]:
                        name = f"{sub}/{rec}/{cam}/{target}.json.gz"
                        blob = archive.extractfile(name).read()
                        raw = json.loads(gzip.decompress(blob))
                        raw_sha = hashlib.sha256(blob).hexdigest()
                        if raw["archive_sha256"] != digest or raw_sha != expected.pop(
                            (sub, rec, cam, target)
                        ):
                            raise ValueError(
                                "different pixel packet or original trajectory"
                            )
                        cv2.setRNGSeed(0)
                        gaps = (
                            recover(packet, raw["poses"], target, k, model, all_anchors)
                            if None in raw["poses"]
                            else {}
                        )
                        output.append(
                            dict(
                                name=name,
                                cohort=folder,
                                input_sha256=digest,
                                raw_sha256=raw_sha,
                                gaps=gaps,
                            )
                        )
        if expected:
            raise ValueError("missing trajectory")
    if len(output) != 202:
        raise ValueError("incomplete roster")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--all-anchors", action="store_true")
    print(
        json.dumps(
            run(**vars(parser.parse_args())), allow_nan=False, separators=(",", ":")
        )
    )
