<div align="center">

# EvidenceScene: The Spatial State Engine for Code-as-Policies Robot Agents

**Tiwater**<br>
[research@tiwater.com](mailto:research@tiwater.com)

[**CaP Quick-Reference & Recipes**](docs/cap-guide.md) • [**Project Page & Live 3D Twin**](https://tiwater.github.io/evidencescene/) • [**Technical Report (PDF)**](https://tiwater.github.io/evidencescene/assets/papers/evidencescene.pdf) • [**Developer Guide**](docs/v4-developer-guide.md) • [**Service Architecture**](docs/architecture/evidencescene-service-architecture.md) • [**Benchmarks**](https://tiwater.github.io/evidencescene/benchmark/) • [**License (AGPL-3.0 / Commercial)**](LICENSING.md)

</div>

---

**EvidenceScene (`v4.13.0`)** is a **pure-physics, stateful 4D spatial state engine** built to give **Code-as-Policies (CaP)** robot agents and human operators a single, revision-pinned source of truth for calibrated 3D geometry, 6-DoF grasp/push/bimanual affordances, exact 2D Minkowski placement slots (stateless or registered), tri-state 3D swept clearance, unified read-only articulated fixture queries, zoomed ROI inspection, and cross-time physical verification.

- **Zero Core Neural Dependencies:** Core `evidencescene` runs deterministically on CPU using only NumPy, SciPy, OpenCV, Pillow, and portable C11/SIMD kernels (`AVX-512` / `AVX2`). Optional decoupled front-end adapters in `evidencescene.perception` lazy-load **SAM 3** and **C-Fast-FoundationStereo**.
- **Strict Epistemic Honesty (Fail-Closed):** Unobserved, occluded, masked, out-of-FOV, or evicted space explicitly returns `unknown` (with an actionable `reobservation_hint`) or `RevisionConflict`—never fabricated `clear` or `verified`.
- **Zero Benchmark / Embodiment Coupling:** Pure calibrated physics and geometry only, statically guarded by `tools/check_arch.py` (strict inter+intra DAG, module line ceilings, and forbidden-token purity checks).

<div align="center">
  <img src="docs/assets/figures/fig_v4_spatial_engine_arch.svg" alt="EvidenceScene Modular 5-Layer Spatial State Engine Architecture" width="96%"/>
</div>

## Verified Single-Process CPU Performance (`v4.13.0`, Ryzen 9 9950X)

| CaP Operation | API Call | p50 (ms) | p95 (ms) |
| :--- | :--- | ---: | ---: |
| **3D Swept Clearance** (capsule + carried OBB) | `scene.queries.swept_clearance(...)` | **0.20** | **0.27** |
| **Calibrated Pixel → 3D + PCA Normal** (8 pts) | `scene.queries.query_pixels(...)` | **0.40** | **0.57** |
| **Receptacle Stability Verification** | `scene.queries.verify_receptacle_stability(...)` | **4.21** | **4.88** |
| **2D Minkowski Drop Slots** (40×28 cm + stack) | `scene.queries.propose_drop_slots(...)` | **11.38** | **11.94** |
| **6-DoF Reach-Aware Grasp Affordances** | `scene.queries.entity_affordances(...)` | **12.13** | **13.76** |
| **Full 2-Cam 320×240 4D Ingest** (P1 + P2 + P4) | `scene.writer.ingest_frames(...)` | **20.71** | **22.06** |

## 12-Line Code-as-Policies (CaP) End-to-End Example

The same thin client API (`evidencescene.client.SceneClient`) runs zero-copy in-process (`SceneClient.in_process`) or against a local multi-process daemon (`evidencescene serve` + `SceneClient.connect`):

```python
from evidencescene import CalibratedRGBDFrame, PlaneHint, SceneClient, SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D

client = SceneClient.in_process(SceneService())
scene = client.open_scene("cell_01", frame_id="world", if_exists="attach")

# 1. Ingest calibrated RGB-D + optional 2D mask (`auto` -> `hybrid`, exact 3D dedup retires shadow obj_N ghosts)
ing = scene.writer.ingest_frames(
    [CalibratedRGBDFrame(camera_id="cam0", rgb_u8=rgb, depth_m=depth_m, intrinsics_3x3=K, world_from_camera_4x4=T_wc, sensor_clock_id="sim_clock", observation_ns=1_000_000_000)],
    plane_hint=PlaneHint.horizontal(0.0),
    mask_hints=[EntityMaskHint2D("cam0", mask_bool_hw=item_mask, entity_id_hint="mug")],
    enable_entity_graph=True, enable_clearance_field=True,
)
cur = ing["cursor"]

# 2. Query 3D surface XYZ + PCA normal + entity_id, 6-DoF grasp, stateless Minkowski drop slot, and swept clearance
px    = scene.queries.query_pixels([{"camera_id": "cam0", "u": 160, "v": 120, "patch_radius_px": 2}], at_cursor=cur)
grasp = scene.queries.entity_affordances("mug", intent="pick", max_jaw_width_m=0.08, expected_cursor=cur)
slots = scene.queries.propose_drop_slots("tray", item_footprint_xy_m=(0.14, 0.05), packing_mode="auto")
clear = scene.queries.swept_clearance([start_xyz, via_xyz, goal_xyz], Capsule3D((0,0,0), (0,0,0.08), 0.02), held_obb="auto")
```

See [**`docs/cap-guide.md`**](docs/cap-guide.md) for all 7 copy-pasteable CaP recipes and parameter checklists.

## Core Capabilities

- **Stateful 4-Plane Service (`evidencescene.service`, `evidencescene.client`):** Single-owner MVCC `SceneStore` exposing four orthogonal planes (`writer`, read-only `queries`, `viewer`, reactive `watcher`) with two-level observation/substep `SceneCursor`s, zero-copy in-process embedding, and HTTP / Unix-socket / POSIX-SHM / SSE daemon transport.
- **Pillar 1 — 4D Volumetric Entity Graph (`evidencescene.volumetric`):** Calibrated multi-view 3D entity OBBs & support/containment edges, mask-hint vs. unhinted 3D deduplication, deterministic crowded-pile unmerging, zone-tagged residuals, `anti_split_3d` seam annotation, bounded LRU eviction, and occlusion-honest `SceneStateDiff`.
- **Pillar 2 — Tri-State Swept Clearance & Contact Verification (`evidencescene.volumetric`, `evidencescene.contact_verification`):** Continuous 3D capsule + carried-object swept clearance (`clear` / `blocked` / `unknown`, bounded `mark_entity_held` OBB offsets, `R_eff` preservation on position-only waypoints, terminal goal-radius exclusion, unified robot-link capsule self-exclusion, and cross-modal contact verification).
- **Pillar 3 — Manipulation Grounding, Affordances & Precision Mating (`evidencescene.spatial_relations`, `evidencescene.affordance`):** Calibrated `query_pixels` (3D XYZ + camera-oriented PCA normal + honest validity), 6-DoF grasp synthesis (`rim_pinch`, standing parallax cone, reach-limited Stage A/B, self-rim collar), exact 2D Minkowski drop-slot synthesis with optimal placement yaw, edge-on Z-band slab revolute & prismatic articulation, and millimeter-scale bimodal mating alignment.
- **Pillar 4 — 4D Tracking, Revisable Surfaces & Optional Perception Adapters (`evidencescene.tracking`, `evidencescene.surface`, `evidencescene.perception`):** Fast 30 Hz 4D ROI tracking + Schur-gated RGB-D visual odometry, lineage-indexed revisable surfels, portable C11/SIMD kernels, and optional lazy-loaded **SAM 3** & **C-Fast-FoundationStereo** adapters.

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

- [**CaP Quick-Reference & Recipes**](docs/cap-guide.md) — copy-pasteable recipes, return schemas, and gotcha checklist for Code-as-Policies agents
- [**Developer Guide**](docs/v4-developer-guide.md) — 4-plane client API, epistemic guarantees, and optional perception adapters
- [**Service Architecture**](docs/architecture/evidencescene-service-architecture.md) — 5-layer strict DAG, MVCC `SceneStore`, and binary/SHM/SSE wire specification
- [**Measured Surfaces Guide**](docs/measured-surfaces.md) — persistent static surface reconstruction contracts
- [**Examples**](examples/) & [**Verified Benchmark Receipts**](benchmarks/receipts/) — runnable scripts and archived measurements (`make perf`, `make tables`, `make paper`)

## Citation

```bibtex
@techreport{evidencescene2026,
  title       = {{EvidenceScene}: The Spatial State Engine for Code-as-Policies Robot Agents},
  author      = {{Tiwater}},
  institution = {{Tiwater}},
  type        = {Technical Report},
  number      = {v4.13.0},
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
