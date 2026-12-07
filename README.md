<div align="center">

# EvidenceScene: The Spatial Engine for Robot Agents

**Tiwater**<br>
[research@tiwater.com](mailto:research@tiwater.com)

[**Project Page & Live 3D Twin**](https://tiwater.github.io/evidencescene/) • [**Technical Report (PDF)**](https://tiwater.github.io/evidencescene/assets/papers/evidencescene.pdf) • [**Developer Guide**](docs/v4-developer-guide.md) • [**Service Architecture**](docs/architecture/evidencescene-service-architecture.md) • [**Benchmarks**](https://tiwater.github.io/evidencescene/benchmark/) • [**Releases**](https://github.com/tiwater/evidencescene/releases) • [**License (AGPL-3.0 / Commercial)**](LICENSING.md)

</div>

---

**EvidenceScene** is a **stateful 4D spatial state engine** that gives robot-use agents and human operators a single, revision-pinned source of truth for measured 3D geometry, physical relations, swept clearance, and tracking history. Multiple producers (calibrated RGB-D cameras, 4D trackers, robot controllers, human reviewers) write into one MVCC `SceneStore`, while 3D viewers, planning agents, and reactive watchers read and subscribe concurrently—embedded zero-copy in-process (`SceneClient.in_process`) or over a standalone local daemon (`evidencescene serve`).

> **Epistemic honesty:** EvidenceScene never hallucinates unobserved geometry. Occluded, masked, out-of-FOV, or stale queries explicitly return `unknown` or `RevisionConflict` rather than fabricating `clear` or `verified`.

<div align="center">
  <img src="docs/assets/figures/fig_v4_spatial_engine_arch.svg" alt="EvidenceScene Modular 5-Layer Spatial Engine Architecture" width="96%"/>
</div>

## Core Capabilities

- **Stateful 4-Plane Service (`evidencescene.service`, `evidencescene.client`):** Single-owner MVCC `SceneStore` exposing four orthogonal planes (`writer`, `queries`, `viewer`, `watcher`) with optimistic concurrency (`SceneCursor`), zero-copy in-process embedding, and HTTP / Unix-socket / POSIX-SHM / SSE daemon transport.
- **4D Volumetric Scene Graph & Affordances (`evidencescene.volumetric`, `evidencescene.affordance`, `evidencescene.spatial_relations`):** Calibrated multi-view 3D entity states with bounded LRU retention, persistent receptacle cavities (with sparse-stereo mask ray-plane fusion & archived 5 mm eviction baselines), class-agnostic 3D structural affordances & reach-aware 6-DoF grasp synthesis (standing parallax cone validation, self-rim collar isolation, canonicalized intents), automatic `SceneStateDiff` (`disappeared_observed_free` vs. `occluded_unknown`), and 4D cross-time tracking with Schur-gated visual odometry.
- **Tri-State Swept Clearance, Precision Mating & Contact Verification (`evidencescene.volumetric`, `evidencescene.contact_verification`):** Continuous 3D capsule + held-object swept clearance (`clear` / `blocked` / `unknown`, with terminal goal-radius exclusion, `collision_phase` reporting, and merged region memory), sub-centimeter bimodal foreground & coaxial mating verification with seam-visibility gating, and cross-modal contact receipt verification.
- **Pure-Sensor 6-DoF Tracking, Revisable Surfaces & Optional Perception Adapters (`evidencescene.tracking`, `evidencescene.surface`, `evidencescene.perception`, `evidencescene._native`):** Deterministic CPU/CUDA multiview RGB-D pose tracking with Schur observability gating, lineage-indexed revisable surfels, portable C11/SIMD kernels (`AVX-512` / `AVX2`), plus lazy-loaded optional front-end adapters for **SAM 3** (`SAM3ConceptSegmenter`, O(1)-VRAM `SAM3VideoMaskTracker`) and **C-Fast-FoundationStereo** (commercial ONNX + fail-closed L-R `valid_mask` gating) with zero core neural dependencies.

For interactive 4-camera 3D twin replays, operator–agent handoff demos, head-to-head tracking comparisons (BundleTrack, FoundationPose, Open3D), and SIRA closed-loop evaluations, see the [**Project Page**](https://tiwater.github.io/evidencescene/), [**Benchmarks**](https://tiwater.github.io/evidencescene/benchmark/), and [**Technical Report (PDF)**](https://tiwater.github.io/evidencescene/assets/papers/evidencescene.pdf).

## Installation & Quick Start

Requires Python >= 3.10, NumPy >= 1.26, SciPy >= 1.11, OpenCV >= 4.8, and Pillow >= 10.

```bash
git clone https://github.com/tiwater/evidencescene.git
cd evidencescene
pip install -e ".[dev]"          # core spatial engine (zero neural deps)
# Optional extras:
#   pip install -e ".[cuda12]"   # CUDA 12 multiview tracking acceleration
#   pip install -e ".[sam3]"     # optional SAM 3 concept segmentation & O(1) video tracking
#   pip install -e ".[stereo]"   # optional NVIDIA C-Fast-FoundationStereo ONNX + L-R valid_mask
pytest
```

Run the multi-client service demo, start a daemon, or try the interactive operator–agent handoff:

```bash
python examples/v4_stateful_service.py
evidencescene serve --host 127.0.0.1 --port 8765 --scene-id cell_01
evidencescene scene-handoff --interactive
```

Embed directly in Python using the same frozen client API as the standalone daemon:

```python
from evidencescene import CalibratedRGBDFrame, SceneClient, SceneService

client = SceneClient.in_process(SceneService())
scene = client.open_scene("cell_01", frame_id="world", if_exists="attach")

before = scene.writer.ingest_frames([frame_t0])
after = scene.writer.ingest_frames([frame_t1])

entities = scene.queries.entity_states(expected_cursor=after["cursor"])
delta = scene.queries.scene_delta(before["cursor"], after["cursor"])
```

## Documentation & Reproducibility

- [Developer Guide](docs/v4-developer-guide.md) — API contracts, epistemic verdicts, coordinate frames, and common recipes
- [Service Architecture](docs/architecture/evidencescene-service-architecture.md) — 5-layer DAG, MVCC `SceneStore`, and 4-plane transport specification
- [Measured Surfaces Guide](docs/measured-surfaces.md) — persistent static surface reconstruction contracts
- [Examples](examples/) & [Verified Benchmark Receipts](benchmarks/receipts/) — runnable scripts and SHA-256 archived measurements (`make perf`, `make tables`, `make paper`)

## Citation

```bibtex
@techreport{tiwater2026evidencescene,
  title       = {{EvidenceScene}: The Spatial Engine for Robot Agents},
  author      = {{Tiwater}},
  institution = {{Tiwater}},
  type        = {Technical Report},
  number      = {v4.10.1},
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
