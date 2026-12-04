"""Collect matched manual, assisted and autonomous inspection trials in the SO-101 simulator."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic_ns

import numpy as np
from sira.config import SceneConfig
from sira.host_driver import create_host_driver

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from inspection_target import inspect_point
from so101_inspection import reconstruct_tabletop, sim_clock


def operator_command(mode, goal, end, suggestion):
    print(f"Goal XYZ {goal.round(4)}, end effector {np.asarray(end).round(4)} (sim_world metres).")
    prompt = "Enter absolute XYZ or stop: "
    if mode == "assisted":
        print(f"Planner suggests {suggestion.round(4)}.")
        prompt = "Enter accept, absolute XYZ to override, or stop: "
    while True:
        try:
            value = input(prompt).strip()
        except EOFError:
            return None, "end_of_input"
        if value == "stop":
            return None, "operator_stop"
        if value == "accept" and mode == "assisted":
            return suggestion, "planner_confirmed"
        try:
            point = np.array([float(v) for v in value.split()])
        except ValueError:
            point = np.array([])
        if point.shape == (3,) and np.isfinite(point).all():
            return point, "manual"
        print("Expected three finite coordinates in metres.")


def trial(driver, args, log):
    start = monotonic_ns()
    def event(kind, **data):
        elapsed = monotonic_ns() - start
        print(json.dumps(dict(event=kind, elapsed_ns=elapsed, **data), allow_nan=False),
              file=log, flush=True)
        return elapsed

    store, snap, entity, points, height, digest, cameras = reconstruct_tabletop(driver)
    event("trial_start", mode=args.mode, operator=args.operator, trial_id=args.trial_id,
          input_source=("scripted" if args.scripted_input else "terminal") if args.mode != "autonomous" else "planner",
          backend="mujoco_so101", config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
          cloud_sha256=digest, cameras=cameras, tolerance_m=.015, max_commands_per_stage=3)
    reached = []
    takeovers = 0
    reason = "command_limit"
    recovery_ns = None
    authority = "manual" if args.mode == "manual" else "planner"
    for stage, y in enumerate((-.09, .09)):
        vertex = int(np.linalg.norm(points - [.34, y, height], axis=1).argmin())
        snap = store.select_surface_point(snap.cursor, entity, vertex, reviewer_id="trial_protocol",
                                          reason="scheduled inspection target")
        offset = np.array([0., 0., .07])
        goal = points[vertex] + offset
        changed_at = event("initial_target" if stage == 0 else "target_changed", stage=stage,
                           cursor=asdict(snap.cursor), vertex=vertex, goal_m=goal.tolist())
        success = False
        for attempt in range(3):
            suggestion = None
            if args.mode != "manual":
                plan = snap.assess_selected_point(maximum_age_ns=2_000_000_000, **sim_clock(driver))
                target = inspect_point(snap, plan, plan.surface_selection.entity_point_m, **sim_clock(driver))
                if target["decision"] != "target_available":
                    reason = target["reason"]
                    event("unavailable", stage=stage, reason=reason)
                    break
                suggestion = np.asarray(target["scene_point_m"]) + offset
            if args.mode == "autonomous":
                command, source = suggestion, "planner"
            else:
                end = driver.low_level_get_robot_state()["ee_pos_m"]
                command, source = operator_command(args.mode, goal, end, suggestion)
                if command is None:
                    reason = source
                    break
            next_authority = "manual" if source == "manual" else "planner"
            if authority == "planner" and next_authority == "manual":
                takeovers += 1
                event("takeover", stage=stage, cursor=asdict(snap.cursor))
            authority = next_authority
            event("command", stage=stage, attempt=attempt, source=source, cursor=asdict(snap.cursor),
                  command_m=command.tolist())
            feedback = driver.low_level_move_ee(*command, steps=80)
            end = driver.low_level_get_robot_state()["ee_pos_m"]
            error = float(np.linalg.norm(end - goal))
            success = bool(feedback["ok"] and error <= .015)
            when = event("endpoint", stage=stage, end_m=end, error_m=error, success=success,
                         sim_time_ns=sim_clock(driver)["reference_ns"])
            if success:
                if stage == 1:
                    recovery_ns = when - changed_at
                break
        reached.append(success)
        if not success:
            break
    completed = reached == [True, True]
    event("trial_end", completed=completed, reason="completed" if completed else reason,
          takeovers=takeovers, recovery_ns=recovery_ns,
          recovery_observation_ns=monotonic_ns()-start-changed_at if len(reached)==2 else None)
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("manual", "assisted", "autonomous"), required=True)
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--operator", help="Pseudonymous operator identifier")
    parser.add_argument("--scripted-input", action="store_true", help="Tag a non-human protocol validation")
    args = parser.parse_args()
    if args.mode != "autonomous" and (not args.operator or (not sys.stdin.isatty() and not args.scripted_input)):
        parser.error("Manual and assisted trials require an operator ID and a terminal or explicit scripted input")
    with args.output.open("x", encoding="utf-8") as log:
        driver = create_host_driver("mujoco_so101", SceneConfig.from_file(args.config))
        try:
            trial(driver, args, log)
        finally:
            driver.close()
