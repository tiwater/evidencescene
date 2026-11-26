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
