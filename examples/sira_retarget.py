"""Compare cached and revalidated tabletop inspection targets in the SIRA SO-101 simulator."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import sira.mujoco_so101_driver as so101
from sira.config import SceneConfig
from sira.host_driver import create_host_driver

from evidencescene import spatial_runtime

INSPECTION_CLEARANCE_M = 0.07
APPROACH_TOLERANCE_MM = 15


def select(driver, y):
    selection = driver.low_level_select_surface_target(
        entity_id="fixed_tabletop",
        target_xyz_m=[0.34, y, 1.0],
        reviewer_id="scripted_operator",
        reason="inspect tabletop",
    )
    if not selection["ok"]:
        raise RuntimeError(f"Could not select a measured point: {selection}")
    return selection["selected_surface_target"]


def assess(driver):
    result = driver.low_level_assess_spatial_requirements(task_mode="selected_point")
    if result["status"] != "satisfied":
        raise RuntimeError(f"Inspection target unavailable: {result}")
    return result


def trial(config, first_y, second_y, *, recheck):
    driver = create_host_driver("mujoco_so101", SceneConfig.from_file(config))
    try:
        # Use the simulator's in-process EvidenceScene runtime.
        driver.set_evidencescene_url(None)
        reconstruction = driver.reconstruct_scene_evidencescene()
        cloud = np.asarray(reconstruction["surfels"], dtype="<f8")
        first = select(driver, first_y)
        plan = assess(driver)
        latest = select(driver, second_y) if second_y != first_y else first
        checks = []
        point = plan["scene_point_m"]
        if recheck:
            check = driver.low_level_revalidate_spatial_requirements(
                plan["assessment_id"]
            )
            checks.append(check)
            if (
                check["decision"] == "invalidate_plan"
                and check["reason"] == "surface_selection_changed"
            ):
                plan = assess(driver)
                check = driver.low_level_revalidate_spatial_requirements(
                    plan["assessment_id"]
                )
                checks.append(check)
            if check["decision"] != "target_available":
                raise RuntimeError(f"Inspection held before motion: {check}")
            point = check["scene_point_m"]

        # Both policies request the same 7 cm inspection clearance.
        offset = np.array([0.0, 0.0, INSPECTION_CLEARANCE_M])
        command = np.asarray(point) + offset
        goal = np.asarray(latest["scene_point_m"]) + offset
        start = driver.low_level_get_robot_state()["ee_pos_m"]
        feedback = driver.low_level_move_ee(*command, steps=80)
        end = driver.low_level_get_robot_state()["ee_pos_m"]
        if not feedback["ok"]:
            raise RuntimeError(f"Simulator refused inspection approach: {feedback}")
        return {
            "cameras": reconstruction["cameras_used"],
            "cloud_sha256": hashlib.sha256(cloud.tobytes()).hexdigest(),
            "initial_selection_m": first["scene_point_m"],
            "latest_selection_m": latest["scene_point_m"],
            "checks": checks,
            "start_m": start,
            "command_m": command.tolist(),
            "end_m": end,
            "error_to_latest_goal_mm": float(1000 * np.linalg.norm(goal - end)),
        }
    finally:
        driver.close()


def run(config):
    cases = {}
    for name, first, last in (
        ("unchanged", -0.09, -0.09),
        ("left_to_right", -0.09, 0.09),
        ("right_to_left", 0.09, -0.09),
    ):
        cached = trial(config, first, last, recheck=False)
        checked = trial(config, first, last, recheck=True)
        # Match the measured selections and robot state consumed by both policies.
        for key in ("cameras", "initial_selection_m", "latest_selection_m", "start_m"):
            if cached[key] != checked[key]:
                raise RuntimeError(f"Comparison inputs differ for {name}: {key}")
        if checked["error_to_latest_goal_mm"] > APPROACH_TOLERANCE_MM:
            raise RuntimeError(
                f"Revalidated approach missed the 15 mm tolerance for {name}"
            )
        if first == last and cached["error_to_latest_goal_mm"] > APPROACH_TOLERANCE_MM:
            raise RuntimeError("Cached approach missed the unchanged control")
        if first != last and cached["error_to_latest_goal_mm"] <= APPROACH_TOLERANCE_MM:
            raise RuntimeError(f"Cached approach reached the revised goal for {name}")
        decisions = [c["decision"] for c in checked["checks"]]
        expected = (
            ["target_available"]
            if first == last
            else ["invalidate_plan", "target_available"]
        )
        if decisions != expected:
            raise RuntimeError(
                f"Unexpected selection decisions for {name}: {decisions}"
            )
        cases[name] = {"cached": cached, "revalidated": checked}
    return {
        "evidence_source": "simulator",
        "backend": "sira-mujoco-so101",
        "mujoco_version": mujoco.__version__,
        "selection_input": "scripted",
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "source_sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, spatial_runtime.__file__, so101.__file__)
        },
        "inspection_clearance_m": INSPECTION_CLEARANCE_M,
        "approach_tolerance_mm": APPROACH_TOLERANCE_MM,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = run(args.sim_config)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
