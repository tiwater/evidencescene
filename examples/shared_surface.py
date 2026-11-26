"""Export a 3D mesh and a spatial query from the same in-process scene revision."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from evidencescene.spatial_state import SceneStore, SpatialSnapshot
from evidencescene.surface import PersistentPlanarSurfaceConfig, PersistentPlanarSurfaceReconstructor


def export(snapshot: SpatialSnapshot, owner_id: str, output: Path):
    surface = snapshot.surfaces[owner_id]
    identity = {
        "cursor": asdict(snapshot.cursor),
        "frame_id": snapshot.frame_id,
        "geometry_ref": asdict(surface.reference),
    }
    with (output / "surface.ply").open("w", encoding="ascii") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"comment {json.dumps(identity)}\n")
        stream.write(f"element vertex {len(surface.vertices_m)}\n")
        stream.write("property double x\nproperty double y\nproperty double z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        stream.write(f"element face {len(surface.triangles)}\n")
        stream.write("property list uchar int vertex_indices\nend_header\n")
        for xyz, rgb in zip(surface.vertices_m, surface.colors_rgb_u8):
            print(*xyz, *rgb, file=stream)
        for face in surface.triangles:
            print(3, *face, file=stream)
    result = {
        **identity,
        "ready": surface.ready,
        "reason": surface.reason,
        "vertex_count": len(surface.vertices_m),
        "triangle_count": len(surface.triangles),
        "sensor_clock_id": surface.sensor_clock_id,
        "observations": [asdict(item) for item in surface.evidence],
    }
    (output / "query.json").write_text(json.dumps(result, indent=2) + "\n")


def export_entity(snapshot: SpatialSnapshot, entity_id: str, ply_path: Path):
    """Export a scene-frame point cloud and return the machine query embedded in its header."""
    pose = snapshot.entity_poses[entity_id]
    points = pose.surface_points_in_scene()
    if points is None:
        raise ValueError("The selected pose has no bound surface")
    geometry = pose.geometry
    query = {
        "cursor": asdict(snapshot.cursor), "frame_id": snapshot.frame_id, "entity_id": entity_id,
        "entity_revision": pose.revision, "scene_from_entity": pose.scene_from_entity.tolist(),
        "geometry_ref": asdict(geometry.reference), "surface_observations": list(geometry.observation_ids),
        "source_id": pose.source_id, "pose_observation": pose.observation_id,
        "sensor_clock_id": pose.sensor_clock_id, "observation_ns": pose.observation_ns,
        "admission_reason": pose.admission_reason, "marginal_pose_rank": pose.marginal_pose_rank,
        "admission": asdict(pose.admission) if pose.admission is not None else None,
        "vertex_count": len(points),
        "category": asdict(snapshot.entity_category(entity_id, include_review_history=True)),
    }
    selection = snapshot.selected_surface_target()
    if selection is not None and selection.selection.entity_id == entity_id:
        query["selected_surface_target"] = asdict(selection)
    query = json.loads(json.dumps(query))  # Use the same JSON representation for both readers.
    with ply_path.open("w", encoding="ascii") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"comment {json.dumps(query)}\n")
        stream.write(f"element vertex {len(points)}\n")
        stream.write("property double x\nproperty double y\nproperty double z\nend_header\n")
        for xyz in points:
            print(*xyz, file=stream)
    return query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    owner = PersistentPlanarSurfaceReconstructor(config=PersistentPlanarSurfaceConfig(min_observations_to_commit=1))
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 41), np.linspace(-0.1, 0.1, 41))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    rgb = np.full(points.shape, (60, 140, 210), dtype=np.uint8)
    update = owner.integrate_points(
        points, rgb, coordinate_frame="table", observation_id="sample-1", timestamp_ns=1000,
        plane_normal=(0, 0, 1), plane_offset_m=0.0, plane_support_count=len(points), plane_rmse_m=0.0,
    )
    if not update.accepted:
        raise RuntimeError(update.status)
    store = SceneStore("table")
    snapshot = store.publish_surface(store.snapshot().cursor, "tabletop", owner.snapshot(), sensor_clock_id="sim")
    args.output.mkdir(parents=True, exist_ok=True)
    export(snapshot, "tabletop", args.output)


if __name__ == "__main__":
    main()
