"""Compute one causal GPU hand-landmark observation per original RGB frame."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from evidencescene.tracking._grasp_support import MODEL_SHA256


def run(data, model, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError(model)
    out.mkdir(parents=True, exist_ok=True)
    for clip in json.loads((data / "plan.json").read_text()):
        source = data / "inputs" / clip["filename"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if not source.stem.endswith(digest):
            raise ValueError(source)
        path = out / (source.stem + ".json.gz")
        if path.exists():
            saved = json.loads(gzip.decompress(path.read_bytes()))
            if (
                saved["source_sha256"] != digest
                or saved["model_sha256"] != MODEL_SHA256
                or len(saved["hands"]) != clip["frames"]
            ):
                raise ValueError(path)
            continue
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model), delegate=BaseOptions.Delegate.GPU
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        hands = []
        with (
            ZipFile(source) as z,
            vision.HandLandmarker.create_from_options(opts) as det,
        ):
            for i in range(clip["frames"]):
                bgr = cv2.imdecode(
                    np.frombuffer(z.read(f"rgb/{i:06d}.jpg"), np.uint8),
                    cv2.IMREAD_COLOR,
                )
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                r = det.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), i + 1
                )
                hand = None
                if len(r.hand_landmarks) == 1:
                    hand = dict(
                        pixels=[[p.x, p.y] for p in r.hand_landmarks[0]],
                        world=[[p.x, p.y, p.z] for p in r.hand_world_landmarks[0]],
                        side=r.handedness[0][0].category_name,
                    )
                hands.append(hand)
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(
            gzip.compress(
                json.dumps(
                    dict(source_sha256=digest, model_sha256=MODEL_SHA256, hands=hands)
                ).encode(),
                mtime=0,
            )
        )
        tmp.replace(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("data", "model", "out"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    run(a.data, a.model, a.out)
