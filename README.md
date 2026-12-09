<div align="center">

# EvidenceScene: The Spatial Engine for Robot Agents

**Tiwater**<br>
[research@tiwater.com](mailto:research@tiwater.com)

[**Architecture (`ARCHITECTURE.md`)**](ARCHITECTURE.md) • [**Python SDK Quickstart**](docs/python-quickstart.md) • [**Measured Surfaces**](docs/measured-surfaces.md) • [**License (AGPL-3.0 / Commercial)**](LICENSING.md)

</div>

---

**EvidenceScene (`v0.13.0`)** is a **pure-physics, shared stateful 4D spatial state engine** for robot operators and robot agents—equally usable from TAMP/MoveIt planners, ROS 2 nodes, VLA/RL controllers, teleoperation interfaces, and Code-as-Policies (CaP) Python scripts. It provides a single, revision-pinned MVCC source of truth for calibrated 3D geometry, 6-DoF geometric contact proposals, exact 2D Minkowski placement slots, tri-state 3D swept clearance, unified read-only articulated fixture queries, zoomed ROI inspection, and cross-time physical verification.

- **Zero Core Neural Dependencies:** Core `evidencescene` runs deterministically on CPU using only NumPy, SciPy, OpenCV, Pillow, and portable C11/SIMD kernels (`AVX-512` / `AVX2`). Optional decoupled front-end adapters in `evidencescene.perception` lazy-load **SAM 3** and **C-Fast-FoundationStereo**.
- **Strict Epistemic Honesty (Fail-Closed):** Unobserved, occluded, masked, out-of-FOV, or evicted space explicitly returns `unknown` (with an actionable `reobservation_hint`) or `RevisionConflict`—never fabricated `clear` or `verified`.
- **Strictly Orthogonal, First-Class Robot SDK (`v0.13.0`):** Closed `6 + 10 + 12 + 6 + 3` plane surface with zero `**options` escape hatches, first-class MVCC geometric `RobotSpec` / `RobotState` (3D Cartesian capsules & reach bounds only — zero URDF/IK coupling), typed algebraic specs (`SweptPathQuery | CorridorQuery | ToolTipQuery | WholeArmTrajectoryQuery`, `VerificationCheck`, `PrecisionQuery`), and immutable frozen Receipt dataclasses with `.to_dict()`, canonical `cursor` / `status`, and zero NLP task-verb or benchmark coupling—statically guarded by `tools/check_arch.py`.

<div align="center">
  <img src="docs/figures/spatial_engine_architecture.svg" alt="EvidenceScene Modular 5-Layer Spatial State Engine Architecture" width="96%"/>
</div>

## Verified Single-Process CPU Performance (`v0.13.0`, Ryzen 9 9950X)

| Spatial Operation | API Call | p50 (ms) | p95 (ms) |
| :--- | :--- | ---: | ---: |
| **3D Swept Clearance** (capsule + carried OBB) | `scene.queries.check_clearance(waypoints)` | **0.20** | **0.27** |
| **Calibrated Pixel → 3D + PCA Normal** (8 pts) | `scene.queries.query_pixels(...)` | **0.40** | **0.57** |
| **Receptacle Stability Verification** | `scene.queries.verify(StabilityCheck(...))` | **4.21** | **4.88** |
| **2D Minkowski Drop Slots** (40×28 cm + stack) | `scene.queries.propose_drop_slots("tray", ...)` | **11.38** | **11.94** |
| **6-DoF Reach-Aware Contact Proposals** | `scene.queries.propose_contacts(...)` | **12.13** | **13.76** |
| **Full 2-Cam 320×240 4D Ingest** (P1 + P2 + P4) | `scene.writer.ingest_frames(...)` | **20.71** | **22.06** |

## 12-Line End-to-End Python Example

The same thin client API (`evidencescene.SceneClient`) runs zero-copy in-process (`SceneClient.in_process`) or against a local multi-process daemon (`evidencescene serve` + `SceneClient.connect`), returning immutable typed Receipt dataclasses:

```python
# The package root exports only the thin client and Layer-0 types: touching every export
# loads no numpy/cv2/scipy. Server entrypoints live in `evidencescene.server`, and
# numpy-backed geometric value types in their own subpackages.
from evidencescene import (
    ContactProposalParams, EffectorSpec, IngestConfig, PixelQueryItem, PlaneHint,
    RobotSpec, RobotState, SceneClient, SceneOpenParams,
)
from evidencescene.server import SceneService
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D

robot = RobotSpec(effectors={"default": EffectorSpec(max_jaw_width_m=0.08, tool_capsules_local=(Capsule3D((0, 0, 0), (0, 0, 0.08), 0.02),))})
scene = SceneClient.in_process(SceneService()).open_scene(
    "cell_01", SceneOpenParams(frame_id="world", robot=robot)
)

# 1. Ingest calibrated RGB-D + frame-synced robot state + optional 2D mask (`auto` -> `hybrid`)
ing = scene.writer.ingest_frames(
    [CalibratedRGBDFrame(camera_id="cam0", rgb_u8=rgb, depth_m=depth_m, intrinsics_3x3=K, world_from_camera_4x4=T_wc, sensor_clock_id="sim_clock", observation_ns=1_000_000_000)],
    config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
    robot_state=RobotState(base_pose_xyyaw=(0.0, -0.45, 0.0), link_capsules_world=arm_capsules),
    plane_hint=PlaneHint.horizontal(0.0),
    mask_hints=[EntityMaskHint2D("cam0", mask_bool_hw=item_mask, entity_id_hint="mug")],
)
cur = ing.cursor

# 2. Query 3D surface XYZ + PCA normal, 6-DoF contacts, Minkowski drop slots, and 1-arg swept clearance
px    = scene.queries.query_pixels([PixelQueryItem("cam0", 160, 120, patch_radius_px=2)], at_cursor=cur)
grasp = scene.queries.propose_contacts(
    "mug", ContactProposalParams(contact_mode="auto", keep_upright=True), expected_cursor=cur
)
slots = scene.queries.propose_drop_slots("tray", item=(0.14, 0.05))
clear = scene.queries.check_clearance([start_xyz, via_xyz, goal_xyz])
```

See [**`docs/python-quickstart.md`**](docs/python-quickstart.md) for all 7 copy-pasteable recipes, typed Receipt schemas, and parameter checklists.

## Core Capabilities

- **Stateful Service (`evidencescene.server`, `evidencescene.client`):** Single-owner MVCC `SceneStore` exposed through five planes (`handle`, `writer`, read-only `queries`, `viewer`, reactive `watcher`) with two-level observation/substep `SceneCursor`s, frozen Layer-0 request specs & typed Receipts, zero-copy in-process embedding, and HTTP / Unix-socket / POSIX-SHM / SSE daemon transport. Protocol version negotiation fails closed in both directions and on the in-process transport.
- **Pillar 1 — 4D Volumetric Entity Graph (`evidencescene.volumetric`):** Calibrated multi-view 3D entity OBBs & support/containment edges, mask-hint vs. unhinted 3D deduplication, deterministic crowded-pile unmerging, zone-tagged residuals, `anti_split_3d` seam annotation, bounded LRU eviction, and occlusion-honest `SceneStateDiff`.
- **Pillar 2 — Tri-State Swept & Whole-Arm Clearance (`evidencescene.volumetric`, `evidencescene.contact_verification`):** Continuous 3D capsule + carried-object swept clearance AND whole-arm link-capsule trajectory clearance (`WholeArmTrajectoryQuery`) returning `clear` / `blocked` / `unknown`, ray-confirmed robot-link capsule self-clearing, bidirectional `HoldEntity`/`ReleaseEntity` ↔ `RobotState` held-entity sync, `R_eff` preservation on position-only waypoints, terminal goal-radius exclusion, and cross-modal contact verification.
- **Pillar 3 — Manipulation Grounding, Contact Geometry & Precision Mating (`evidencescene.spatial_relations`, `evidencescene.affordance`):** Calibrated `query_pixels` (3D XYZ + camera-oriented PCA normal + honest validity), pure-geometry 6-DoF contact synthesis (`auto`, `antipodal`, `rim_pinch`, `handle_wrap`, `normal_press`, `planar_push` + `max_tilt_rad` / `keep_upright`), exact 2D Minkowski drop-slot synthesis with optimal placement yaw, edge-on Z-band slab revolute & prismatic articulation, and millimeter-scale bimodal mating alignment.
- **Pillar 4 — 4D Tracking, Revisable Surfaces & Optional Perception Adapters (`evidencescene.volumetric`, `evidencescene.surface`, `evidencescene.perception`):** Fast 30 Hz 4D ROI tracking + Schur-gated RGB-D visual odometry, lineage-indexed revisable surfels, portable C11/SIMD kernels, and optional lazy-loaded **SAM 3** & **C-Fast-FoundationStereo** adapters.

## Installation & Verification

Requires Python >= 3.10, NumPy >= 1.26, SciPy >= 1.11, OpenCV >= 4.8, and Pillow >= 10.

```bash
git clone https://github.com/tiwater/evidencescene.git
cd evidencescene
pip install -e ".[dev]"          # core spatial engine (zero neural deps)
# Optional extras:
#   pip install -e ".[cuda12]"   # CUDA 12 multiview tracking acceleration
#   pip install -e ".[sam3]"     # optional SAM 3 concept segmentation & O(1) video tracking
#   pip install -e ".[stereo]"   # optional NVIDIA C-Fast-FoundationStereo ONNX + L-R valid_mask
python tools/check_arch.py --report-sizes
pytest -q
```

Start a standalone daemon or run the multi-client example:

```bash
python examples/v4_stateful_service.py
evidencescene serve --host 127.0.0.1 --port 8765 --scene-id cell_01
evidencescene scene-handoff --interactive
```

## Documentation & Reproducibility

- [**System Architecture (`ARCHITECTURE.md`)**](ARCHITECTURE.md) — authoritative architectural design, 4-plane MVCC contracts, dataflow, invariants, and honest roadmap / open architectural gaps
- [**Python SDK Quickstart & Recipes**](docs/python-quickstart.md) — copy-pasteable recipes, typed Receipt schemas, and parameter checklist for robot stacks (TAMP/MoveIt, ROS 2, VLA/RL, teleop, and CaP)
- [**Measured Surfaces Guide**](docs/measured-surfaces.md) — persistent static surface reconstruction contracts
- [**Examples**](examples/) & [**Verified Benchmark Receipts**](benchmarks/receipts/) — runnable scripts and archived measurements (`make perf`, `make tables`, `make paper`)

## Citation

```bibtex
@techreport{evidencescene2026,
  title       = {{EvidenceScene}: The Spatial Engine for Robot Agents},
  author      = {{Tiwater}},
  institution = {{Tiwater}},
  type        = {Technical Report},
  number      = {v0.13.0},
  year        = {2026},
  url         = {https://tiwater.github.io/evidencescene/}
}
```

## Licensing

**EvidenceScene** is dual-licensed by **Tiwater** (see [`LICENSING.md`](LICENSING.md)):

| License | Intended Use | Terms |
| :--- | :--- | :--- |
| **[GNU AGPL-3.0](LICENSE)** | Universities, research institutions, personal study, and AGPL-3.0 open-source projects | Free to use, modify, and distribute under the copyleft terms of GNU AGPL-3.0 |
| **[Tiwater Commercial License](LICENSING.md)** | Closed-source commercial robots, hardware shipping, proprietary production deployments, OEM/SDK integration, and hosted services | Commercial agreement without AGPL-3.0 source-disclosure obligations — contact [sales@tiwater.com](mailto:sales@tiwater.com) |

Copyright © 2026 Tiwater.
