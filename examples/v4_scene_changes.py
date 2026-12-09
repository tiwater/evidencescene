"""Compare two synthetic RGB-D observations through the EvidenceScene stateful service and export a PLY."""

import argparse
from pathlib import Path

import numpy as np

from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneService
from evidencescene import SceneClient

from evidencescene.protocol.requests import SceneOpenParams


def tabletop_frame(left_px, color=(210, 60, 30), height_m=0.04, *, observation_ns=0):
    """Render a flat tabletop and an optional block top, as seen from above."""
    rgb = np.full((96, 96, 3), 150, dtype=np.uint8)
    depth = np.full((96, 96), 0.60, dtype=np.float32)
    if left_px is not None:
        rgb[36:60, left_px:left_px + 16] = color
        depth[36:60, left_px:left_px + 16] = 0.60 - height_m
    return CalibratedRGBDFrame(
        camera_id="overhead",
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=np.array([[150, 0, 48], [0, 150, 48], [0, 0, 1]], dtype=np.float64),
        world_from_camera_4x4=np.array(
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.60], [0, 0, 0, 1]],
            dtype=np.float64,
        ),
        sensor_clock_id="demo",
        observation_ns=observation_ns,
    )


def write_cloud(path, cloud):
    rows = cloud.data["surfels"]
    with path.open("w", encoding="ascii") as output:
        print("ply", "format ascii 1.0", sep="\n", file=output)
        cursor = cloud.cursor
        print("comment scene", cursor.scene_id, cursor.epoch, cursor.revision, file=output)
        print("element vertex", len(rows), file=output)
        for axis in ("x", "y", "z"):
            print("property float", axis, file=output)
        for channel in ("red", "green", "blue"):
            print("property uchar", channel, file=output)
        print("end_header", file=output)
        for x, y, z, r, g, b, _ in rows:
            print(x, y, z, round(255 * r), round(255 * g), round(255 * b), file=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination PLY file")
    args = parser.parse_args()

    service = SceneService()
    try:
        with SceneClient.in_process(service) as client:
            scene = client.open_scene("demo_table", SceneOpenParams(frame_id="world"))
            before = scene.writer.ingest_frames([tabletop_frame(40, observation_ns=0)])
            after = scene.writer.ingest_frames([tabletop_frame(48, observation_ns=100_000_000)])
            delta = scene.queries.changes(before.cursor, after.cursor)
            for entity_id, change in delta.entity_deltas.items():
                print(entity_id, change["delta_class"], change["translation_xyz_m"])
            for entity_id, entity in after.entity_states_3d.items():
                print(entity_id, "observed by", entity["observing_camera_ids"])
            cloud = scene.viewer.surfels(expected_cursor=after.cursor)
            write_cloud(args.output, cloud)
    finally:
        service.shutdown()


if __name__ == "__main__":
    main()
