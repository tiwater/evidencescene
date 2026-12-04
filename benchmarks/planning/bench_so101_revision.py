"""Measure cached, any-revision and dependency-aware inspection policies in MuJoCo."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sira.config import SceneConfig
from sira.host_driver import create_host_driver

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from evidencescene.observability import evaluate_schur_observability_gate
from inspection_target import inspect_point
from so101_inspection import reconstruct_tabletop, sim_clock


def trial(driver, event, policy):
    store, initial, entity, points, height, digest, cameras = reconstruct_tabletop(driver)
    first, second = [int(np.linalg.norm(points - [.34, y, height], axis=1).argmin()) for y in (-.09, .09)]
    snap = store.select_surface_point(initial.cursor, entity, first, reviewer_id="scripted_operator",
                                      reason="inspect initial point")
    clock = sim_clock(driver)
    plan = snap.assess_selected_point(maximum_age_ns=2_000_000_000, **clock)
    before = inspect_point(snap, plan, plan.surface_selection.entity_point_m, **clock)
    if before["decision"] != "target_available":
        raise ValueError("Initial target unavailable")
    if event == "reset_and_reselect":
        store.reset(snap.cursor)
        store, snap, rebuilt_entity, rebuilt_points, _, rebuilt_digest, _ = reconstruct_tabletop(driver, store=store)
        if rebuilt_digest != digest or rebuilt_entity != entity or not np.array_equal(points, rebuilt_points):
            raise ValueError("Reconstruction changed across a stationary simulator reset")
    if event in ("change_target", "reset_and_reselect"):
        snap = store.select_surface_point(snap.cursor, entity, second, reviewer_id="scripted_operator",
                                          reason="move inspection to alternate point")
    elif event == "unrelated_reference":
        # The simulation world origin is fixed by construction.
        prior = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
        snap = store.publish_pose(snap.cursor, "sim_world_origin", np.eye(4), frame_id=snap.frame_id, gate=prior,
                                  source_id="known_sim_world_frame", observation_id="fixed_origin",
                                  sensor_clock_id="mujoco-time", observation_ns=clock["reference_ns"])
    planned_cursor = asdict(plan.evidence.cursor)
    current = inspect_point(snap, plan, plan.surface_selection.entity_point_m, **sim_clock(driver))
    if policy == "dependencies":
        replan = current["decision"] != "target_available"
    elif policy == "any_revision":
        replan = snap.cursor != plan.surface_selection.committed_cursor
    else:
        replan = False
    target = before
    if replan:
        plan = snap.assess_selected_point(maximum_age_ns=2_000_000_000, **sim_clock(driver))
        target = inspect_point(snap, plan, plan.surface_selection.entity_point_m, **sim_clock(driver))
    if target["decision"] != "target_available":
        raise ValueError("Target unavailable after replan")
    offset = np.array([0., 0., .07])
    goal = points[second if event in ("change_target", "reset_and_reselect") else first] + offset
    command = np.asarray(target["scene_point_m"]) + offset
    feedback = driver.low_level_move_ee(*command, steps=80)
    end = driver.low_level_get_robot_state()["ee_pos_m"]
    error = float(np.linalg.norm(end - goal))
    return dict(event=event, policy=policy, cloud_sha256=digest, cameras=cameras,
                first_vertex=first, second_vertex=second, reviewer="scripted_operator",
                planned_cursor=planned_cursor, current_selection=asdict(snap.selected_point), dispatch_cursor=asdict(snap.cursor),
                validation=current["decision"], reason=current["reason"], replan=replan,
                goal_m=goal.tolist(), command_m=command.tolist(), end_m=end,
                stale_dispatch=bool(np.linalg.norm(goal-command) > 1e-9),
                simulated_elapsed_s=(sim_clock(driver)["reference_ns"]-clock["reference_ns"])/1e9,
                success_15mm=bool(feedback["ok"] and error <= .015), error_m=error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--events", nargs="+", choices=("unchanged", "unrelated_reference", "change_target",
                                                       "reset_and_reselect"),
                        default=("unchanged", "unrelated_reference", "change_target"))
    args = parser.parse_args()
    rows = []
    for event in args.events:
        for policy in ("cached", "any_revision", "dependencies"):
            driver = create_host_driver("mujoco_so101", SceneConfig.from_file(args.config))
            try:
                rows.append(trial(driver, event, policy))
            finally:
                driver.close()
    args.output.write_text(json.dumps({"backend": "sira-mujoco-so101", "config_sha256":
                              hashlib.sha256(args.config.read_bytes()).hexdigest(), "rows": rows},
                              indent=2, allow_nan=False) + "\n")
