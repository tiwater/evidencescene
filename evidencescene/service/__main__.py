"""CLI entry point for the standalone EvidenceScene v3 Spatial State Runtime Service."""

from __future__ import annotations

import argparse
from typing import Sequence

from evidencescene.service.runtime import EvidenceSceneRuntime
from evidencescene.service.server import EvidenceSceneHTTPApp, create_evidencescene_server


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evidencescene-serve",
        description="Run standalone EvidenceScene v3 Spatial State Runtime + Human 3D Visual Interface",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8895, help="Bind port (default 8895)")
    parser.add_argument("--frame-id", default="sim_world", help="Canonical scene coordinate frame ID")
    parser.add_argument("--sensor-host", default=None, help="Optional calibrated RGB-D & robot kinematics host URL (e.g. http://127.0.0.1:8880)")
    parser.add_argument("--voxel-size-m", type=float, default=0.009, help="Surfel fusion voxel size in meters")
    parser.add_argument("--planar-cell-size-m", type=float, default=0.020, help="Persistent planar surface mesh cell size in meters")
    args = parser.parse_args(argv)

    runtime = EvidenceSceneRuntime(
        frame_id=args.frame_id,
        voxel_size_m=args.voxel_size_m,
        planar_cell_size_m=args.planar_cell_size_m,
    )
    app = EvidenceSceneHTTPApp(runtime, sensor_host_url=args.sensor_host)
    server = create_evidencescene_server(app, host=args.host, port=args.port)
    print(
        f"EvidenceScene v3 Spatial State Runtime listening on http://{args.host}:{args.port} "
        f"(viewer=/viewer, api=/v1/snapshot, sensor_host={args.sensor_host or 'push-only'})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
