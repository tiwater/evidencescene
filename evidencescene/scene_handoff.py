"""Human selection and agent revalidation on a synthetic RGB-D tabletop."""

from __future__ import annotations

import json

import numpy as np

from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput


def run_scene_handoff(*, interactive: bool = False) -> None:
    """Exercise the same SDK calls for scripted and terminal selections."""
    runtime = EvidenceSceneRuntime("table")
    frame = RGBDFrameInput(
        camera_id="overhead",
        rgb_u8=np.full((5, 5, 3), 128, dtype=np.uint8),
        depth_m=np.ones((5, 5), dtype=np.float32),
        intrinsics_3x3=np.array([[25, 0, 2], [0, 25, 2], [0, 0, 1]]),
        world_from_camera_4x4=np.eye(4),
    )
    runtime.ingest_rgbd_bundle(
        [frame], clock_id="demo", observation_ns=1, evidence_source="synthetic",
        stride=1, plane_hint=PlaneHint(offset_m=-1.0),
    )
    plan = None
    events = []
    for step in ("select", "revise"):
        view = runtime.surface_target_view("fixed_tabletop")
        points = view["points_m"]
        if interactive:
            print(f"Tabletop vertices in metres, revision {view['cursor']['revision']}")
            for i, (x, y, z) in enumerate(points):
                print(f"{i:2d}   {x:+.2f}  {y:+.2f}  {z:+.2f}")
            while True:
                choice = input(f"Vertex to {step} [0–{len(points) - 1}]: ").strip()
                if choice.isascii() and choice.isdecimal() and int(choice) < len(points):
                    index = int(choice)
                    break
                print("Enter a listed vertex number.")
        else:
            index = 0 if plan is None else len(points) - 1
        pick = runtime.select_surface_target(
            entity_id=view["entity_id"], point_index=index, expected_cursor=view["cursor"],
            reviewer_id="operator" if interactive else "scripted_operator", reason="inspect tabletop",
        )
        if not pick["ok"]:
            raise RuntimeError(pick)
        event = {"selected_target": pick["selected_surface_target"]}
        if plan is not None:
            event["previous_plan"] = runtime.revalidate_spatial_requirements(plan["assessment_id"])
            runtime.release_assessment(plan["assessment_id"])
        plan = runtime.assess_spatial_requirements(task_mode="selected_point", expected_cursor=pick["cursor"])
        event["agent_check"] = runtime.revalidate_spatial_requirements(plan["assessment_id"])
        events.append(event)
        if interactive:
            if "previous_plan" in event:
                print("Previous plan:", event["previous_plan"]["decision"])
            print("Agent:", event["agent_check"]["decision"], event["agent_check"]["scene_point_m"])
    runtime.release_assessment(plan["assessment_id"])
    if not interactive:
        print(json.dumps({"evidence_source": "synthetic", "frame_id": view["frame_id"], "events": events}, indent=2))
