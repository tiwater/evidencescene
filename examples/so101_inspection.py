"""Run a revision-aware inspection approach in the optional TRAX MuJoCo SO-101 simulator."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from trax.config import SceneConfig
from trax.host_driver import create_host_driver

from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.spatial_state import GeometryRef, ObjectSurface, PoseTangent, SceneStore
from inspection_target import inspect_point


def sim_clock(driver):
    # The optional driver owns MuJoCo mjData and advances it synchronously on dispatch.
    return dict(reference_clock_id="mujoco-time", reference_ns=round(driver._data.time * 1e9))


def execute(driver, store, plan):
    snap = store.snapshot()
    clock = sim_clock(driver)
    target = inspect_point(snap, plan, plan.surface_selection.entity_point_m, **clock)
    record = {"target": target, "dispatched": False, "check_time_ns": clock["reference_ns"]}
    if target["decision"] == "target_available":
        # Approach a fixed tabletop point from 7 cm above in the simulator world frame.
        command = np.array(target["scene_point_m"]) + [0, 0, .07]
        start = driver.low_level_get_robot_state()["ee_pos_m"]
        feedback = driver.low_level_move_ee(*command, steps=80)
        end = driver.low_level_get_robot_state()["ee_pos_m"]
        error = float(np.linalg.norm(command - end))
        record.update(dispatched=True, start_m=start, command_m=command.tolist(), feedback=feedback,
                      measured_end_m=end, error_m=error, within_15mm=bool(feedback["ok"] and error <= .015))
    return record


def reconstruct_tabletop(driver, *, store=None):
    if driver.evidence_source != "simulator":
        raise ValueError("This example requires the MuJoCo simulator")
    reconstruction = driver.reconstruct_scene_evidencescene()
    surfels = np.array(reconstruction["surfels"])
    points = surfels[:, :3]
    digest = hashlib.sha256(surfels.astype("<f8").tobytes()).hexdigest()
    if store is None:
        store = SceneStore("sim_world")
    # The inspected workspace frame is the known simulator world, fixed by construction.
    # Use an explicit frame prior, independent of the driver's camera observability report.
    prior = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    entity = "fixed_tabletop"
    height = driver.low_level_get_robot_state()["workspace_bounds_m"]["table_top_z_m"]
    table = np.abs(points[:, 2] - height) <= .008
    points = points[table]
    surface = ObjectSurface.from_points(entity, GeometryRef("sim-rgbd", 0, 1), (digest,),
                                        points, surfels[table, 6].astype(int))
    snap = store.publish_pose(store.snapshot().cursor, entity, np.eye(4), frame_id="sim_world", gate=prior,
                              source_id="known_sim_world_frame", observation_id=digest,
                              sensor_clock_id="mujoco-time", observation_ns=sim_clock(driver)["reference_ns"], geometry=surface,
                              tangent=PoseTangent("entity_from_scene", "right"))
    return store, snap, entity, points, height, digest, reconstruction["cameras_used"]


def run(driver):
    store, snap, entity, points, height, digest, cameras = reconstruct_tabletop(driver)
    attempts = []
    prior_plan = None
    selections = []
    for y in (-.09, .09):
        vertex = int(np.linalg.norm(points - [.34, y, height], axis=1).argmin())
        snap = store.select_surface_point(snap.cursor, entity, vertex, reviewer_id="scripted_operator",
                                          reason="inspect alternate tabletop location")
        selections.append(asdict(snap.selected_point))
        if prior_plan is not None:
            attempts.append(execute(driver, store, prior_plan))
        plan = snap.assess_selected_point(maximum_age_ns=2_000_000_000, **sim_clock(driver))
        attempts.append(execute(driver, store, plan))
        prior_plan = plan
    return {"backend": "trax-mujoco-so101", "selection_input": "scripted", "source_cameras": cameras,
            "cloud_sha256": digest, "table_points": len(points), "selections": selections, "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    driver = create_host_driver("mujoco_so101", SceneConfig.from_file(args.sim_config))
    try:
        receipt = run(driver)
    finally:
        driver.close()
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    first, stale, second = receipt["attempts"]
    if not (first["within_15mm"] and second["within_15mm"] and not stale["dispatched"]
            and stale["target"]["reason"] == "surface_selection_changed"):
        raise SystemExit("Simulated inspection acceptance failed; see receipt")
