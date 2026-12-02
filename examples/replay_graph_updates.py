"""Replay captured Laval optimizer updates and their reduced Jacobians into a scene."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.observability.task_observability import evaluate_task_observability, inspection_point_jacobian
from evidencescene.spatial_state import GeometryRef, ObjectSurface, PoseTangent, RegisteredDepth, SceneStore
from shared_surface import export_entity
from live_geometry import LiveGeometry
from inspection_target import choose_observation, inspect_measured_surface, inspect_point


def verified_bytes(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Capture digest mismatch: {path}")
    return content


def measured_geometry(directory, row, update, camera_from_entity):
    artifact = update["input_artifact"]
    digest = artifact["sha256"]
    if digest != row["captured_input_sha256"]:
        raise ValueError("Pose and geometry originate from different optimizer inputs")
    with np.load(BytesIO(verified_bytes(directory / artifact["path"], digest)), allow_pickle=False) as data:
        camera_points = data["camera_points"]
        inliers = data["inliers"]
        if (camera_points.ndim != 2 or camera_points.shape[1] != 3
                or inliers.dtype != np.bool_ or inliers.shape != (len(camera_points),)):
            raise ValueError("Expected an inlier flag for each camera-space measurement")
        points = camera_points[inliers & np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > 0)]
    if not len(points):
        return None
    # Invert the stored rotation numerically to preserve measurements even when
    # the archived matrix is only orthonormal within the admission tolerance.
    local = np.linalg.solve(camera_from_entity[:3, :3], (points - camera_from_entity[:3, 3]).T).T
    ref = GeometryRef("optimizer-input-inliers", 0, row["sequence_index"])
    return ObjectSurface.from_points(str(update["object"]), ref, (digest,), local, np.ones(len(local), dtype=int))


def publish_keyframe_view(store, snapshot, entity, frame, directory, record, tracker, detector, locate=None):
    import cv2
    from PIL import Image
    from explore_rgb import detect_view

    if record["index"] != frame or tracker["index"] != frame or record["status"] != "available":
        raise ValueError("Expected matching RGB and owner evidence for the tracked frame")
    content = (directory / "sample" / f"{frame}.png").read_bytes()
    image = Image.open(BytesIO(content)).convert("RGB")
    entry = tracker["tracker_entry"]
    if hashlib.sha256(image.tobytes()).hexdigest() != entry["rgb_sha256"]:
        raise ValueError("RGB pixels differ from the archived tracker input")
    archive = verified_bytes(directory / "sam-owner" / record["mask_artifact"], record["mask_sha256"])
    with np.load(BytesIO(archive), allow_pickle=False) as data:
        depth_mm = data["depth_mm"]
        mask = cv2.erode(data["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if hashlib.sha256(mask.tobytes()).hexdigest() != entry["mask_sha256"]:
        raise ValueError("Owner mask differs from the archived tracker input")
    if depth_mm.dtype != np.uint16 or depth_mm.shape != (image.height, image.width):
        raise ValueError("Expected registered uint16 depth in the RGB image grid")
    if hashlib.sha256((depth_mm.astype(np.float32) / 1000).tobytes()).hexdigest() != entry["depth_m_sha256"]:
        raise ValueError("Depth pixels differ from the archived tracker input")
    calibration = (directory / "sample/camera.json").read_bytes()
    camera = json.loads(calibration)
    fx, fy, cx, cy = (camera[k] for k in ("focalX", "focalY", "centerX", "centerY"))
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    if (not np.array_equal(matrix, entry["intrinsics"]) or any(camera.get("distortion", []))
            or (camera["width"], camera["height"]) != image.size):
        raise ValueError("RGB calibration differs from the rectified tracker grid")
    binding = RegisteredDepth(snapshot.frame_id, hashlib.sha256(calibration).hexdigest(),
                              hashlib.sha256(depth_mm.tobytes()).hexdigest(), (fx, fy, cx, cy))
    pose = snapshot.entity_poses[entity]
    view = detect_view(*detector, image, content, source_id="tracker_rgb", sensor_clock=pose.sensor_clock_id,
                       observation_ns=pose.observation_ns, locate=locate)
    view = replace(view, registered_depth=binding)
    snapshot = store.publish_semantics(snapshot.cursor, view)
    match = view.match_owner_mask(mask, mask_id=entry["mask_sha256"], minimum_iou=.5, minimum_margin=.1)
    if match.candidate_index is not None:
        snapshot = store.ground_candidate(snapshot.cursor, view.source_id, view.observation_id, match.candidate_index,
                                          mask_id=entry["mask_sha256"], mask=mask, depth_mm=depth_mm,
                                          camera_frame=binding.camera_frame, camera_matrix=matrix,
                                          calibration_id=binding.calibration_id)
        snapshot = store.associate_candidate(snapshot.cursor, view.source_id, view.observation_id,
                                             match.candidate_index, entity_id=entity,
                                             association_source="tracker_mask_iou", evidence_id=match.mask_id)
    return snapshot, match


def review_keyframe(store, snapshot, entity, match, image_path, reviewer):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.widgets import Button, TextBox
    from PIL import Image

    view = snapshot.semantic_views[match.source_id]
    index = match.candidate_index
    candidate = view.candidates[index] if index is not None else None
    content = verified_bytes(image_path, view.observation_id)
    image = Image.open(BytesIO(content)).convert("RGB")
    points = snapshot.entity_poses[entity].surface_points_in_scene()
    fig = plt.figure(figsize=(11, 6))
    fig.subplots_adjust(bottom=.32)
    rgb = fig.add_subplot(121)
    rgb.imshow(image)
    if candidate is not None:
        left, top, right, bottom = candidate.bbox_xyxy
        rgb.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor="yellow"))
        location = candidate.surface_location
        depth_label = f" · Z={location.median_xyz_m[2]:.3f} m" if location else ""
        rgb.set_title(f"#{index} {candidate.label}{depth_label}")
    else:
        rgb.set_title("No associated region")
    rgb.set_axis_off()
    cloud = fig.add_subplot(122, projection="3d")
    if points is not None and len(points):
        cloud.scatter(*points.T, s=12)
        cloud.set_box_aspect(np.maximum(np.ptp(points, axis=0), 1e-6))
    cloud.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=snapshot.frame_id)
    fig.suptitle(f"Entity {entity} · scene revision {snapshot.cursor.revision}")
    label = TextBox(fig.add_axes((.16, .19, .52, .05)), "Category  ", initial=candidate.label if candidate else "")
    reason = TextBox(fig.add_axes((.16, .11, .52, .05)), "Reason  ")
    save = Button(fig.add_axes((.72, .19, .23, .06)), "Apply category")
    save.set_active(candidate is not None)
    select = Button(fig.add_axes((.72, .10, .23, .06)), "Save picked point")
    feedback = fig.text(.16, .045, "Double-click a measured point to select it.")
    result = snapshot

    picked = None
    marker = None

    def pick(event):
        nonlocal picked, marker
        if event.inaxes is not cloud or not event.dblclick or points is None or not len(points):
            return
        from mpl_toolkits.mplot3d import proj3d
        x, y, _ = proj3d.proj_transform(*points.T, cloud.get_proj())
        pixels = cloud.transData.transform(np.column_stack((x, y)))
        distances = np.linalg.norm(pixels - (event.x, event.y), axis=1)
        nearby = np.flatnonzero(distances <= 8)
        picked = int(nearby[0]) if len(nearby) == 1 else None
        if marker is not None:
            marker.remove()
            marker = None
        if picked is None:
            feedback.set_text("Rotate or zoom to isolate one measured point.")
        else:
            marker = cloud.scatter(*points[picked], color="red", s=45)
            feedback.set_text(f"Vertex {picked} selected. Enter a reason to save.")
        fig.canvas.draw_idle()

    def save_point(_event):
        nonlocal result
        try:
            result = store.select_surface_point(snapshot.cursor, entity, picked, reviewer_id=reviewer,
                                                reason=reason.text.strip())
        except ValueError as exc:
            feedback.set_text(str(exc))
            fig.canvas.draw_idle()
            return
        plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", pick)
    select.on_clicked(save_point)

    def apply(_event):
        nonlocal result
        try:
            result = store.correct_candidate_label(
                snapshot.cursor, view.source_id, view.observation_id, index,
                label=label.text.strip(), reviewer_id=reviewer, reason=reason.text.strip(),
            )
        except ValueError as exc:
            feedback.set_text(str(exc))
            fig.canvas.draw_idle()
            return
        plt.close(fig)

    save.on_clicked(apply)
    plt.show(block=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observability", type=Path, help="Directory containing observability.json and reduced matrices")
    parser.add_argument("capture", type=Path, help="Action-specific graph-feedback.json")
    geometry_output = parser.add_mutually_exclusive_group()
    geometry_output.add_argument("--live-ply", type=Path, help="Update one viewer PLY asynchronously from the newest pending snapshot")
    geometry_output.add_argument("--geometry-dir", type=Path, help="Publish and export each admitted update's measured inliers")
    parser.add_argument("--laval-action", type=Path, help="Run Florence on the admitted keyframes of this Laval action")
    parser.add_argument("--required-category", help="Require this independently supported entity label in task assessments")
    parser.add_argument("--locate", help="Add full-image phrase grounding to the tracked keyframe views")
    parser.add_argument("--reviewer", help="Open an interactive review window for each associated region")
    parser.add_argument("--task-jacobian", type=Path, help="JSON Nx6 local task gradients in optimizer tangent coordinates")
    parser.add_argument("--maximum-frame-lag", type=int, help="Evaluate task freshness in logical replay frames")
    parser.add_argument("--maximum-model-stddev", type=float, nargs="+", help="One local model deviation limit per task row")
    parser.add_argument("--observation-models", type=Path, help="JSON object mapping candidate IDs to independent whitened pose Jacobians")
    parser.add_argument("--observation-times-ms", type=Path,
                        help="JSON mapping observation model IDs to estimated acquisition times in milliseconds")
    parser.add_argument("--inspect-point", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Resolve an entity-fixed inspection target in metres after plan revalidation")
    parser.add_argument("--inspection-radius-m", type=float,
                        help="Inspect current surface support within this distance of an available target")
    args = parser.parse_args()
    follow_selection = bool(args.reviewer and args.inspect_point is None and args.task_jacobian is None)
    if args.inspection_radius_m is not None and (
        not np.isfinite(args.inspection_radius_m) or args.inspection_radius_m < 0 or args.maximum_frame_lag is None
        or (args.inspect_point is None and not follow_selection)
    ):
        parser.error("--inspection-radius-m needs a nonnegative finite radius and a freshness-checked inspection target")
    if args.inspect_point is not None and args.maximum_frame_lag is None:
        parser.error("--inspect-point requires --maximum-frame-lag")
    if args.required_category is not None and (not args.required_category.strip() or not args.laval_action or args.maximum_frame_lag is None):
        parser.error("--required-category requires a nonempty label, --laval-action and --maximum-frame-lag")
    if args.locate is not None and (not args.laval_action or not args.locate.strip()):
        parser.error("--locate requires --laval-action and a nonempty phrase")
    if args.observation_models and args.maximum_frame_lag is None:
        parser.error("--observation-models requires --maximum-frame-lag")
    if args.observation_times_ms and not args.observation_models:
        parser.error("--observation-times-ms requires --observation-models")
    costs = json.loads(args.observation_times_ms.read_text()) if args.observation_times_ms else None
    models = json.loads(args.observation_models.read_text()) if args.observation_models else {}
    if costs is not None and (not isinstance(costs, dict) or set(costs) != set(models)):
        parser.error("Observation times must cover the supplied model IDs exactly")
    if args.maximum_model_stddev is not None and args.maximum_frame_lag is None:
        parser.error("--maximum-model-stddev requires --maximum-frame-lag")
    if args.maximum_frame_lag is not None and (args.maximum_frame_lag < 0 or (not follow_selection and not args.task_jacobian and args.inspect_point is None)):
        parser.error("--maximum-frame-lag requires a nonnegative frame count and --task-jacobian, --inspect-point or --reviewer")
    configured_rows = json.loads(args.task_jacobian.read_text()) if args.task_jacobian else None
    if args.reviewer is not None and (not args.reviewer.strip() or not args.laval_action):
        parser.error("--reviewer needs a non-empty reviewer ID and --laval-action")
    if args.geometry_dir:
        args.geometry_dir.mkdir(parents=True, exist_ok=True)
    action = args.capture.parent.name
    report = json.loads((args.observability / "observability.json").read_bytes())["actions"][action]
    capture = json.loads(verified_bytes(args.capture, report["capture_sha256"]))
    if capture["sequence"] != action or not capture["completed"]:
        raise ValueError("Expected a completed capture of the same action")
    exporter = LiveGeometry(args.live_ply, export_entity) if args.live_ply else nullcontext()
    with exporter as live:
        replay(args, action, report, capture, configured_rows, models, costs, follow_selection, live)
    if args.live_ply:
        print(json.dumps({"live_ply": str(args.live_ply), "written": live.written, "skipped": live.skipped,
                          "last_exported_cursor": asdict(live.last_cursor) if live.last_cursor else None}))


def replay(args, action, report, capture, configured_rows, models, costs, follow_selection, live):
    if args.laval_action:
        from explore_rgb import load_florence
        masks = json.loads((args.laval_action / "sam-owner/results.json").read_text())["records"]
        tracker = [json.loads(line) for line in args.capture.with_name("partial.jsonl").read_text().splitlines()]
        detector = load_florence()
    store = SceneStore(f"{action}/tracker_camera")
    previous_assessment = None
    for row, update in zip(report["rows"], capture["optimizations"], strict=True):
        if any(row[k] != update[k] for k in ("sequence_index", "current_frame", "source_frame")):
            raise ValueError("Reduced matrix and optimizer update identify different frames")
        if not row["native_reproduction_exact"] or not update["success"]:
            raise ValueError("Unverified optimizer update")
        snapshot = store.snapshot()
        output = {"source_frame": row["source_frame"], "current_frame": row["current_frame"],
                  "graph_status": row["status"], "published": False}
        current_assessment = None
        if row["status"] == "connected_to_prior":
            artifact = row["matrix_artifact"]
            matrix = args.observability / action / Path(artifact["path"]).name
            with np.load(BytesIO(verified_bytes(matrix, artifact["sha256"])), allow_pickle=False) as data:
                slot = data["pose_frames"].tolist().index(row["source_frame"])
                gate = evaluate_schur_observability_gate(pose_jacobian_ax=data["a"], candidate_pose_index=slot)
            pose_slot = update["pose_frame_ids"].index(row["source_frame"])
            transform = np.asarray(update["poses"][pose_slot])
            task_rows = configured_rows
            if task_rows is None and args.inspect_point is not None:
                task_rows = inspection_point_jacobian(transform, args.inspect_point).tolist()
            if task_rows is not None:
                assessment = evaluate_task_observability(gate, task_rows)
                output["task_observability"] = dict(**asdict(assessment), jacobian=task_rows,
                                                    matrix_sha256=artifact["sha256"])
            output["gate_reason"] = gate.reason
            if gate.admitted:
                entity = str(update["object"])
                geometry = measured_geometry(args.capture.parent, row, update, transform) if args.geometry_dir or live or args.reviewer or args.inspection_radius_m is not None else None
                snapshot = store.publish_pose(
                    snapshot.cursor, entity, transform, frame_id=snapshot.frame_id, gate=gate, geometry=geometry,
                    source_id="archived_point2pose_graph", observation_id=row["captured_input_sha256"],
                    sensor_clock_id=f"{action}/logical_frame_index", observation_ns=row["source_frame"],
                    tangent=PoseTangent("entity_from_scene", "right"),
                )
                if args.laval_action:
                    frame = row["source_frame"]
                    snapshot, match = publish_keyframe_view(store, snapshot, entity, frame, args.laval_action,
                                                            masks[frame], tracker[frame], detector, locate=args.locate)
                    if args.reviewer:
                        snapshot = review_keyframe(store, snapshot, entity, match,
                                                   args.laval_action / "sample" / f"{frame}.png", args.reviewer)
                    output["region_match"] = asdict(match)
                    output["observation"] = asdict(snapshot.semantic_views["tracker_rgb"])
                    output["entity_category"] = asdict(snapshot.entity_category(entity, include_review_history=True))
                if live is not None and geometry is not None:
                    live.submit(snapshot, entity)
                if geometry is not None and args.geometry_dir:
                    path = args.geometry_dir / f"{action}-update-{row['sequence_index']:04d}.ply"
                    output["surface_query"] = export_entity(snapshot, entity, path)
                    output["ply"] = str(path)
                if task_rows is not None:
                    output["published_task_observability"] = asdict(snapshot.task_observability(entity, task_rows))
                if args.maximum_frame_lag is not None and follow_selection:
                    current_assessment = snapshot.assess_selected_point(
                        reference_clock_id=f"{action}/logical_frame_index", reference_ns=row["current_frame"],
                        maximum_age_ns=args.maximum_frame_lag, maximum_model_stddev=args.maximum_model_stddev,
                        required_category=args.required_category)
                    if current_assessment is None:
                        output["current_inspection"] = {"decision": "hold", "reason": "no_locatable_selection",
                                                        "scene_point_m": None, "cursor": asdict(snapshot.cursor)}
                elif args.maximum_frame_lag is not None:
                    current_assessment = snapshot.assess_spatial_requirements(
                        entity, task_rows, reference_clock_id=f"{action}/logical_frame_index",
                        reference_ns=row["current_frame"], maximum_age_ns=args.maximum_frame_lag,
                        maximum_model_stddev=args.maximum_model_stddev, required_category=args.required_category,
                        required_tangent=PoseTangent("entity_from_scene", "right"),
                    )
                if current_assessment is not None:
                    output["requirements"] = asdict(current_assessment)
                    if models or costs is not None:
                        forecasts = [
                            snapshot.evaluate_observation(current_assessment, candidate_id=name,
                                   tangent=PoseTangent("entity_from_scene", "right"), whitened_pose_jacobian=matrix)
                            for name, matrix in models.items()
                        ]
                        output["observation_forecasts"] = [asdict(forecast) for forecast in forecasts]
                        if costs is not None:
                            output["observation_choice"] = choose_observation(current_assessment, forecasts, costs)
                pose = snapshot.entity_poses[entity]
                output.update(published=True, entity_id=entity, admission=asdict(pose.admission),
                              scene_from_entity=pose.scene_from_entity.tolist(), matrix_sha256=artifact["sha256"],
                              observation_id=pose.observation_id)
        if previous_assessment is not None:
            output["previous_requirements"] = asdict(snapshot.revalidate_spatial_requirements(
                previous_assessment, reference_clock_id=f"{action}/logical_frame_index",
                reference_ns=row["current_frame"],
            ))
        if args.inspect_point is not None or follow_selection:
            clock = dict(reference_clock_id=f"{action}/logical_frame_index", reference_ns=row["current_frame"])
            for name, assessed in (("previous_inspection", previous_assessment), ("current_inspection", current_assessment)):
                if assessed is not None:
                    point = assessed.surface_selection.entity_point_m if follow_selection else args.inspect_point
                    output[name] = inspect_point(snapshot, assessed, point, **clock)
        if args.inspection_radius_m is not None:
            inspection = output.get("current_inspection", output.get("previous_inspection"))
            if inspection is not None and "entity_id" in inspection:
                output["inspection_result"] = inspect_measured_surface(snapshot, inspection, radius_m=args.inspection_radius_m)
        if current_assessment is not None:
            previous_assessment = current_assessment
        selection = snapshot.selected_surface_target()
        if selection is not None:
            output["selected_surface_target"] = asdict(selection)
        output["cursor"] = asdict(snapshot.cursor)
        print(json.dumps(output))


if __name__ == "__main__":
    main()
