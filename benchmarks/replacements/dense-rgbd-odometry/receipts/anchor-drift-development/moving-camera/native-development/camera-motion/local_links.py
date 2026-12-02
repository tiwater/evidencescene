"""Collect four lags of causal camera motion from public registered inputs."""

import argparse
from collections import deque
import gzip
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"first-metric-link"))
from check_alignment import observation_source
from measure_links import load_frame
from evidencescene.tracking._scene_motion_link import SceneMotionLink


def run(cache, scene, target):
    _, folder, k, label = observation_source(cache, scene, target)
    frames = len(list(folder.glob("*.seg.png")))
    anchors = deque(maxlen=8)
    result = []
    for i in range(frames):
        frame = load_frame(folder, i, label, k)
        now = SceneMotionLink(frame,cuda=True)
        for j, earlier in anchors:
            if i-j not in (1,2,4,8):
                continue
            # Each reference would otherwise extract identical descriptors from the current observation.
            earlier.background = lambda gray, mask: (now.points, now.descriptors)
            try:
                fit = earlier.estimate_background(frame)
            finally:
                del earlier.background
            row = dict(source=j, frame=i, source_hash=earlier.evidence, target_hash=frame.evidence_hash)
            if fit is not None:
                row.update(current_from_source=np.linalg.inv(fit[0]).tolist(), validation=fit[3])
            result.append(row)
        anchors.append((i,now))
    return dict(scene=scene,target=target,frames=frames,links=result)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("scene")
    p.add_argument("target")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    a.output.write_bytes(gzip.compress(json.dumps(run(a.cache,a.scene,a.target),allow_nan=False).encode(),mtime=0))
