from pathlib import Path
import sys, json, argparse
import numpy as np
from PIL import Image
from sira.config import SceneConfig
from sira.host_driver import create_host_driver

parser = argparse.ArgumentParser(
    description="Capture calibrated SO-101 endpoint views for the revision figure"
)
parser.add_argument("config", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "benchmarks/planning"), str(root / "examples")]
from bench_so101_revision import trial

out = root / "papers/figures/architecture-sources"
rows = json.loads((root / "benchmarks/receipts/v3/so101-planning.json").read_text())[
    "rows"
]
labels = {}
for policy in ("cached", "dependencies"):
    d = create_host_driver("mujoco_so101", SceneConfig.from_file(args.config))
    try:
        row = trial(d, "change_target", policy)
        recorded = next(
            r for r in rows if r["policy"] == policy and r["event"] == "change_target"
        )
        assert np.allclose(row["end_m"], recorded["end_m"], atol=0.0001, rtol=0)
        frame = d._render_executor.submit(
            d._render_rgbd_on_egl_thread, "front_top"
        ).result(timeout=15)
        Image.fromarray(frame["rgb"]).save(out / f"{policy}.jpg", quality=94)

        def project(point):
            p = (np.linalg.inv(frame["T_world_cam"]) @ [*point, 1])[:3]
            uv = frame["K"] @ p
            return (uv[:2] / uv[2]).tolist()

        labels[policy] = {k: project(recorded[k]) for k in ("goal_m", "end_m")}
    finally:
        d.close()
(out / "projections.json").write_text(json.dumps(labels, indent=2) + "\n")
