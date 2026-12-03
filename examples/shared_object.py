"""Replay a captured pair of SO-101 RGB-D frames and query one entity with two grasp tasks.

From the repository root, run python examples/shared_object.py > result.json.
The capture includes camera calibration and simulator-supplied entity pose and shape hints.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evidencescene import spatial_runtime
from evidencescene.spatial_runtime import (
    EntityObservationHint, EvidenceSceneRuntime, PlaneHint, RGBDFrameInput,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "docs/assets/examples/red-cylinder"


def load_capture(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        frames = []
        for camera in meta["frames"]:
            name = camera["camera_id"]
            frames.append(RGBDFrameInput(
                name, data[name + "_rgb_u8"], data[name + "_depth_f32"],
                np.array(camera["K"]), np.array(camera["world_from_camera"]),
                camera["mount"], camera["fovy_deg"], camera["aspect"],
            ))
    hints = [
        EntityObservationHint(
            h["entity_id"], np.array(h["scene_from_entity"]), h["shape_class"],
            h["crop_radius_xy_m"], h["crop_half_z_m"], h["source_id"],
        )
        for h in meta["entity_hints"]
    ]
    options = dict(clock_id=meta["clock_id"], observation_ns=meta["observation_ns"],
                   evidence_source=meta["evidence_source"], stride=meta["stride"],
                   roi_bounds_m=meta["roi_bounds_m"], plane_hint=PlaneHint(**meta["plane_hint"]), entity_hints=hints)
    return frames, options, meta


def replay(path):
    frames, options, meta = load_capture(path)
    runtime = EvidenceSceneRuntime("sim_world")
    snapshot = runtime.ingest_rgbd_bundle(frames, **options)
    entity = snapshot["entities"]["red_cylinder"]
    clock = dict(reference_clock_id=snapshot["clock_id"], reference_ns=snapshot["observation_ns"])
    queries = {}
    for task in ("body_grasp", "handle_grasp"):
        request = dict(entity_id=entity["entity_id"], task_mode=task, expected_cursor=snapshot["cursor"], **clock)
        if task == "handle_grasp":
            request["entity_point_m"] = [0.028, 0.0, 0.0]
        assessment = runtime.assess_spatial_requirements(**request)
        check = runtime.revalidate_spatial_requirements(assessment["assessment_id"], **clock)
        runtime.release_assessment(assessment["assessment_id"])
        queries[task] = {"request": request, "assessment": assessment, "revalidation": check}
    return {
        "capture": {"producer": meta["producer"], "input": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "entity_hints": "Identity, pose and shape class supplied by the simulator."},
        "sdk_runtime_sha256": hashlib.sha256(Path(spatial_runtime.__file__).read_bytes()).hexdigest(),
        "snapshot": {k: snapshot[k] for k in (
            "cursor", "frame_id", "clock_id", "observation_ns", "evidence_source", "cameras_used",
        )},
        "entity": entity, "queries": queries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=EXAMPLE / "rgbd.npz")
    args = parser.parse_args()
    print(json.dumps(replay(args.input), indent=2, allow_nan=False))
