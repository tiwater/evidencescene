"""Compare pre-dispatch policies on the same SO-101 MuJoCo observations and events."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import mujoco
import numpy as np
from sira.config import SceneConfig
from sira.host_driver import create_host_driver
import sira.mujoco_so101_driver as so101

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
from sira_retarget import INSPECTION_CLEARANCE_M, APPROACH_TOLERANCE_MM
from evidencescene import spatial_runtime
from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.spatial_runtime import (
    EntityObservationHint,
    PlaneHint,
    RGBDFrameInput,
)
from evidencescene.spatial_state import PoseTangent

POLICIES = ("reread_object", "replan_on_revision", "revalidate_dependencies")
TABLE = "fixed_tabletop"
CUP = "red_cylinder"
OFFSET = np.array([0.0, 0.0, INSPECTION_CLEARANCE_M])
EVENTS = [
    ("unchanged", "selected_point", 0),
    ("unrelated_motion", "selected_point", 0),
    ("edit_right", "selected_point", 0),
    ("edit_left", "selected_point", 0),
] + [
    ("yaw_cue_lost", task, yaw)
    for task in ("body_grasp", "handle_grasp")
    for yaw in (0, 90, -90)
]


def body_pose(driver, key):
    bid = driver._body_ids[key]
    transform = np.eye(4)
    transform[:3, 3] = driver._data.xpos[bid]
    transform[:3, :3] = driver._data.xmat[bid].reshape(3, 3)
    return transform


def fixture_pose(runtime, entity, matrix, clock, source):
    """Simulated calibrated fixture measurement, independent of the RGB-D rank test."""
    view = runtime.snapshot()
    gate = evaluate_schur_observability_gate(
        pose_jacobian_ax=np.eye(6), candidate_pose_index=0
    )
    runtime.store.publish_pose(
        view.cursor,
        entity,
        matrix,
        frame_id=view.frame_id,
        gate=gate,
        source_id=source,
        observation_id=source,
        sensor_clock_id=clock[0],
        observation_ns=clock[1],
        tangent=PoseTangent("scene_from_entity", "right"),
    )


def observe(driver, runtime, captures, stage, digest, known_rotation=None):
    # Render once per paired condition; independent GL contexts can differ in RGB bytes.
    mujoco.mj_forward(driver._model, driver._data)
    if stage not in captures:
        captures[stage] = driver._capture_rgbd_inputs()
    bundle = captures[stage]
    digest.update(
        json.dumps(
            [
                bundle[k]
                for k in (
                    "clock_id",
                    "observation_ns",
                    "stride",
                    "roi_bounds_m",
                    "plane_hint",
                )
            ],
            sort_keys=True,
        ).encode()
    )
    frames = []
    for raw in bundle["frames"]:
        digest.update(raw["camera"].encode())
        for k in ("rgb", "depth_m", "K", "T_world_cam"):
            digest.update(np.ascontiguousarray(raw[k]).tobytes())
        frames.append(
            RGBDFrameInput(
                raw["camera"],
                raw["rgb"],
                raw["depth_m"],
                raw["K"],
                raw["T_world_cam"],
                raw["mount"],
                raw["fovy_deg"],
                raw["aspect"],
            )
        )
    hints = []
    for h in bundle["entity_hints"]:
        nominal = np.array(h["scene_from_entity"])
        if known_rotation is not None and h["entity_id"] == CUP:
            nominal[:3, :3] = known_rotation
        digest.update(
            json.dumps(
                {k: v for k, v in h.items() if k != "scene_from_entity"}, sort_keys=True
            ).encode()
        )
        digest.update(nominal.tobytes())
        hints.append(
            EntityObservationHint(
                h["entity_id"],
                nominal,
                h["shape_class"],
                h["crop_radius_xy_m"],
                h["crop_half_z_m"],
                h["source_id"],
            )
        )
    runtime.ingest_rgbd_bundle(
        frames,
        clock_id=bundle["clock_id"],
        observation_ns=bundle["observation_ns"],
        stride=bundle["stride"],
        roi_bounds_m=bundle["roi_bounds_m"],
        evidence_source="simulator",
        plane_hint=PlaneHint(**bundle["plane_hint"]),
        entity_hints=hints,
    )


def nominal_target(snapshot, entity, task, local_point, clock):
    pose = snapshot["entities"].get(entity)
    if (
        not pose
        or pose["sensor_clock_id"] != clock[0]
        or not 0 <= clock[1] - pose["observation_ns"] <= 2_000_000_000
    ):
        return None
    if task == "selected_point":
        sel = snapshot["selected_surface_target"]
        return None if not sel or sel["entity_id"] != entity else sel["scene_point_m"]
    transform = np.array(pose["scene_from_entity"])
    return (transform[:3, :3] @ local_point + transform[:3, 3]).tolist()


def select_point(driver, y, rt):
    selected = driver.low_level_select_surface_target(
        entity_id=TABLE,
        target_xyz_m=[0.34, y, 1.0],
        reviewer_id="scripted_operator",
        expected_cursor=rt.snapshot().cursor,
    )
    if not selected["ok"]:
        raise RuntimeError(selected)


def trial(driver, event, task, yaw, policy, captures):
    driver.set_evidencescene_url(None)
    digest = hashlib.sha256()
    rt = driver._get_local_es_runtime()
    observe(driver, rt, captures, "initial", digest)
    entity = TABLE if task == "selected_point" else CUP
    local = np.array([0.028 if task == "handle_grasp" else 0.0, 0.0, 0.0])
    request = dict(entity_id=entity, task_mode=task)
    y = 0.09 if event == "edit_left" else -0.09
    before = body_pose(driver, "obj-cup-a")
    if entity == TABLE:
        select_point(driver, y, rt)
    else:
        fixture_pose(
            rt, CUP, before, driver._sim_clock(), "initial_fixture_orientation"
        )
        request["entity_point_m"] = local.tolist()
    initial = rt.snapshot_dict()
    plan = driver.low_level_assess_spatial_requirements(
        expected_cursor=initial["cursor"], **request
    )
    if plan["status"] != "satisfied":
        raise RuntimeError(plan)
    if event.startswith("edit_"):
        y = -y
        select_point(driver, y, rt)
    elif event == "unrelated_motion":
        driver._data.qpos[driver._jnt_qpos["obj-cup-a"]] += 0.02
        mujoco.mj_forward(driver._model, driver._data)
        fixture_pose(
            rt,
            CUP,
            body_pose(driver, "obj-cup-a"),
            driver._sim_clock(),
            "unrelated_cup_translation",
        )
    elif event == "yaw_cue_lost":
        # Rotate about the cup's local symmetry axis. Only the scorer receives the new azimuth.
        start = driver._jnt_qpos["obj-cup-a"] + 3
        old = driver._data.qpos[start : start + 4].copy()
        half = math.radians(yaw) / 2
        quat = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
        mujoco.mju_mulQuat(driver._data.qpos[start : start + 4], old, quat)
        mujoco.mj_step(driver._model, driver._data)
        mujoco.mj_forward(driver._model, driver._data)
        observe(driver, rt, captures, "yaw_cue_lost", digest, before[:3, :3])

    start_ee = driver.low_level_get_robot_state()["ee_pos_m"]
    # Score the prescribed tabletop coordinate or a material point on the MuJoCo body.
    truth = body_pose(driver, "obj-cup-a")
    goal = (
        np.array(
            [
                0.34,
                y,
                driver.low_level_get_robot_state()["workspace_bounds_m"][
                    "table_top_z_m"
                ],
            ]
        )
        if entity == TABLE
        else truth[:3, 3] + truth[:3, :3] @ local
    )
    clock = driver._sim_clock()
    started = perf_counter_ns()
    current = rt.snapshot_dict()
    current_pose = current["entities"].get(entity, {})
    revision_changed = initial["entities"][entity][
        "entity_revision"
    ] != current_pose.get("entity_revision")
    point = plan["scene_point_m"]
    replan = False
    if policy == "reread_object":
        point = nominal_target(current, entity, task, local, clock)
        replan = revision_changed or point != plan["scene_point_m"]
        if task == "selected_point":
            latest_selection = current["selected_surface_target"] or {}
            replan |= initial["selected_surface_target"][
                "committed_cursor"
            ] != latest_selection.get("committed_cursor")
    elif policy == "replan_on_revision":
        replan = current["cursor"] != initial["cursor"]
    else:
        checked = driver.low_level_revalidate_spatial_requirements(
            plan["assessment_id"]
        )
        replan = checked["decision"] == "invalidate_plan"
        point = (
            checked["scene_point_m"]
            if checked["decision"] == "target_available"
            else None
        )
    if replan and policy != "reread_object":
        fresh = driver.low_level_assess_spatial_requirements(
            expected_cursor=current["cursor"], **request
        )
        point = fresh.get("scene_point_m") if fresh["status"] == "satisfied" else None
        if fresh.get("assessment_id"):
            driver.low_level_release_assessment(fresh["assessment_id"])
    decision_ms = (perf_counter_ns() - started) / 1e6
    end_error = None
    command_error = None
    if point is not None:
        feedback = driver.low_level_move_ee(*(np.asarray(point) + OFFSET), steps=80)
        if not feedback["ok"]:
            raise RuntimeError(feedback)
        end = np.asarray(driver.low_level_get_robot_state()["ee_pos_m"])
        end_error = float(1000 * np.linalg.norm(end - (goal + OFFSET)))
        command_error = float(1000 * np.linalg.norm(np.asarray(point) - goal))
    elapsed_ms = (perf_counter_ns() - started) / 1e6
    driver.low_level_release_assessment(plan["assessment_id"])
    nominal = nominal_target(current, entity, task, local, clock)
    nominal_error = (
        float(1000 * np.linalg.norm(np.asarray(nominal) - goal))
        if nominal is not None
        else None
    )
    return dict(
        event=event,
        task=task,
        yaw_deg=yaw,
        policy=policy,
        input_sha256=digest.hexdigest(),
        start_ee_m=start_ee,
        initial_target_m=plan["scene_point_m"],
        reference_goal_m=goal.tolist(),
        nominal_target_m=nominal,
        released=point is not None,
        replanned=bool(replan),
        target_revision_changed=revision_changed,
        observed_pose_rank=current_pose.get("observability", {}).get("rank"),
        issued_target_m=point,
        command_error_mm=command_error,
        end_error_mm=end_error,
        wrong_release=command_error is not None
        and command_error > APPROACH_TOLERANCE_MM,
        hindsight_unnecessary_hold=point is None
        and nominal_error is not None
        and nominal_error <= APPROACH_TOLERANCE_MM,
        reached=end_error is not None and end_error <= APPROACH_TOLERANCE_MM,
        decision_ms=decision_ms,
        decision_to_endpoint_ms=elapsed_ms if point is not None else None,
    )


def run(config, repeats):
    rows = []
    for rep in range(repeats):
        for index, (event, task, yaw) in enumerate(EVENTS):
            group = []
            captures = {}
            for j in range(len(POLICIES)):
                policy = POLICIES[(j + rep + index) % len(POLICIES)]
                driver = create_host_driver(
                    "mujoco_so101", SceneConfig.from_file(config)
                )
                try:
                    row = trial(driver, event, task, yaw, policy, captures)
                finally:
                    driver.close()
                row["repeat"] = rep
                group.append(row)
            for field in (
                "input_sha256",
                "start_ee_m",
                "initial_target_m",
                "nominal_target_m",
                "reference_goal_m",
            ):
                if any(r[field] != group[0][field] for r in group):
                    raise ValueError(
                        f"Unpaired {field} for {event}/{task}/{yaw}: {[r[field] for r in group]}"
                    )
            rows.extend(group)
    common_success = {(r["repeat"], r["event"], r["task"], r["yaw_deg"]) for r in rows}
    for r in rows:
        if not r["reached"]:
            common_success.discard((r["repeat"], r["event"], r["task"], r["yaw_deg"]))
    summary = {}
    for policy in POLICIES:
        selected = [r for r in rows if r["policy"] == policy]
        summary[policy] = {
            k: sum(r[k] for r in selected)
            for k in (
                "released",
                "replanned",
                "wrong_release",
                "hindsight_unnecessary_hold",
                "reached",
            )
        }
        summary[policy]["trials"] = len(selected)
        common = [
            r
            for r in selected
            if (r["repeat"], r["event"], r["task"], r["yaw_deg"]) in common_success
        ]
        summary[policy]["common_success_trials"] = len(common)
        summary[policy]["median_common_success_wall_ms"] = (
            median(r["decision_to_endpoint_ms"] for r in common) if common else None
        )
        summary[policy]["median_decision_ms"] = median(
            r["decision_ms"] for r in selected
        )
    return dict(
        evidence_source="SIRA MuJoCo SO-101 simulator",
        mujoco_version=mujoco.__version__,
        tolerance_mm=APPROACH_TOLERANCE_MM,
        repeats=repeats,
        rows=rows,
        summary=summary,
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                config,
                Path(so101.__file__),
                Path(spatial_runtime.__file__),
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.write_text(
        json.dumps(run(args.config, args.repeats), indent=2, allow_nan=False) + "\n"
    )
