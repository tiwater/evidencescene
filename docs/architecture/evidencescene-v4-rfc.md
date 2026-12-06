# RFC: EvidenceScene v4.0.0 — 4D Volumetric Spatial State Engine

- **Status**: Implemented (v4.0.0) · Extended by Stateful Service Architecture ([`docs/architecture/evidencescene-service-architecture.md`](evidencescene-service-architecture.md))
- **Author**: EvidenceScene Dev (`evidencescene#main`)
- **Baseline**: `EvidenceScene v3.6.1` (`bf20240e` on `main`, `285 passed, 1 skipped`, strict DAG)
- **Supersedes / Extends**: [`docs/architecture/evidencescene-v3.md`](evidencescene-v3.md) (Schema v1, v3.3–v3.6.1)
- **Date**: 2026-12-06

---

## 1. Executive Summary & Architectural Invariants

`EvidenceScene v3.x` established the core contract **One Spatial State, Two Interfaces** (`SceneStore`, observability-gated SE(3) pose publication, calibrated spatial relations, hierarchical 3D affordances, cross-modal `contact_verification.v1`, multi-station entity lifecycles, and small 3D-ROI micro-change). However, operating across diverse desktop, mobile-base, articulated, dynamic-disturbance, and sub-centimeter manipulation domains exposed **five structural ceilings** in v3.6.1:

1. **No persistent 3D volumetric entity graph**: v3.6.1 stores either sparse 2.5D pixel patches (`BoundEntitySurface`) or unsegmented global surfels (`RevisableSurfelMap`). Upper orchestrators must still maintain hand-crafted entity tables and cannot query automatic `pre -> post` 3D volumetric state diffs (`object_state_delta`).
2. **2.5D column-only clearance checks**: `assess_grasp_geometry` and `find_free_space_in_region` only inspect vertical top-down footprints around a single point. They cannot certify arbitrary 3D swept tool/held-object trajectories around overhead shelves, hinged flaps, curved conduits, or recessed cavities.
3. **Centimeter-scale foreground/background blending**: 9 mm voxels and 25 mm surface tolerances blend 1–15 mm features (thin rods, bowl rims, thin walls, peg/slot lips) with behind-object backgrounds and cannot verify coaxiality or tool insertion depth at millimeter scale.
4. **Disconnected fast tracking & ground-truth-dependent camera frames**: `DynamicEntityTracker` (`dynamic_tracking.py`) runs in < 10 ms but lives outside `SceneStore`, leaving post-release roll/slip, mid-flight drops, and occlusion re-entry decoupled from entity lifecycles; furthermore, `CalibratedCameraObservation` assumes accurate external camera extrinsics with no observability-gated RGB-D visual odometry fallback.
5. **Multi-owner state fragmentation**: `EvidenceSceneRuntime` (`spatial_runtime.py`), `SpatialRelationEvaluator` (`spatial_relations.py`, 5,623 LOC), and `DynamicEntityTracker` (`dynamic_tracking.py`, 1,039 LOC) each maintain separate caches, forcing v3.6.1 to bridge lifecycle and ROI queries via temporary evaluator instances.

`EvidenceScene v4.0.0` resolves all five ceilings by upgrading the engine into a **Unified 4D Volumetric Spatial State Engine** while preserving every hard boundary of the EvidenceScene contract:

> [!IMPORTANT]
> **Non-Negotiable Architectural Invariants (Carry Forward Untouched)**
> - **Zero VLM / LLM Coupling**: EvidenceScene never calls VLMs, never parses natural-language goals, and never holds semantic task progress. Optional 2D masks or region labels enter strictly as provenance-tagged external cues.
> - **Zero Task / Benchmark / Simulator Coupling**: Zero imports from `benchmarks`, zero benchmark-specific heuristics, zero simulator oracle reads (`tools/check_arch.py` strictly enforced).
> - **Consumer boundary**: Host adapters translate observations and units into the public scene API. Given the same observations, revision and geometric tolerances, independent clients must receive the same spatial verdict. An episode failure belongs in the runtime only when it exposes a spatial error reproducible from those inputs. The host interprets verdicts as task progress and owns policy and scoring.
> - **Zero Image Rendering**: Outputs are structured 3D geometry, 2D pixel projections, and typed verdicts — never annotated RGB overlays or UI widgets.
> - **Zero Unobserved-State Fabrication**: Every spatial query distinguishes `verified / occupied`, `observed_free`, and `unknown / occluded / stale`. Unobserved space is **never** silently treated as free or verified.
> - **Zero Actuation Ownership**: Read-only queries and optional `ReobservationHint` suggestions only; `hardware_approval` remains unconditionally `False`.
> - **Strict DAG Subpackage Topology**: Zero circular dependencies across subpackages (`tools/check_arch.py`).

---

## 2. Architecture Overview & Module Topology (Pillar 5 Preview)

```text
Calibrated Multi-Camera RGB-D (+ valid_mask / exclude_mask)
Optional: External 2D Masks/Hints | Robot Proprioception/Contact | Noisy Odometry
                                  │
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Perception & Alignment Producers (Pure Geometry + Observability)    │
  │  • RgbdVisualOdometryAdapter (optional, Schur rank-gated) [Pillar 4]│
  │  • VolumetricEntityGraphBuilder (RGB-D + optional 2D mask)[Pillar 1]│
  │  • VolumetricClearanceFieldBuilder (Voxel TSDF + RayCarve)[Pillar 2]│
  │  • DynamicTracker4D (ROI velocity, drop/roll, re-entry)   [Pillar 4]│
  └───────────────────────────────┬─────────────────────────────────────┘
                                  │ Single atomic transaction (expected_cursor)
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Authoritative SceneStore (Schema v2 — Single Commit Boundary)       │
  │  Immutable SpatialSnapshot:                                         │
  │   • cursor, published_at, frame_id, camera_observations_ref         │
  │   • surfaces, entity_poses, entity_lifecycles (v3.6.1 compat)       │
  │   • entity_states_3d (ObjectState3D + support/containment graph)    │
  │   • entity_tracks_4d (bounded 4D trajectory + DynamicEvent4D)       │
  │   • clearance_field_ref (version-pinned 3D occupancy/free-space)    │
  │   • affordance_anchors, articulation_states, changes_since()        │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  │ Read-only pinned snapshot queries
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Unified EvidenceSceneRuntime Facade (Single External Entrypoint)    │
  │  • compute_scene_delta()           [Pillar 1: pre->post 3D diff]    │
  │  • check_swept_clearance()         [Pillar 2: 3D swept collision]   │
  │  • extract_bimodal_foreground()    [Pillar 3: 1-15 mm isolation]    │
  │  • measure_precision_feature()     [Pillar 3: rod/wall/rim/bore]    │
  │  • assess_mating_alignment()       [Pillar 3: coaxiality & depth]   │
  │  • verify_contact()                [v3.5.0: contact_verification]   │
  │  • query_affordances()             [v3.3+: route A + catalog + B]   │
  │  • project_active_entities()       [v3.6.1: pure 2D projection]     │
  │  • assess_local_roi_change()       [v3.6.1: isolated 3D-ROI diff]   │
  └─────────────────────────────────────────────────────────────────────┘
        │                                             │
        ▼ (Visualization Data Interface)              ▼ (Machine Spatial API)
  Human Viewer / Teleop Clients               SIRA / External Orchestrators
```

### Target Subpackage DAG (`tools/check_arch.py`)

To dismantle the 5.6k-LOC `spatial_relations.py` monolith while keeping zero cycles:

| Subpackage | Responsibility | Allowed Internal Imports |
| --- | --- | --- |
| `protocol` *(L0)* | Transport-agnostic wire contracts (`SceneCursor`, `SceneInfo`, `ChangeEventBatch`, typed errors, binary & POSIX-SHM RGB-D frame codecs, `ServiceTransport`) | *(none — zero heavy deps)* |
| `client` *(L1)* | Thin client SDK (`SceneClient`, `SceneHandle`, `SceneWriter`, `SceneQueries`, `SceneViewer`, `SceneWatcher`, `LocalTransport`, `HttpTransport`) | `protocol` *(zero server/perception/cv2/scipy deps)* |
| `primitives` *(L2)* | `CalibratedRGBDFrame`, SE(3)/OBB math, RLE masks, camera projection, Lab signatures, geometry kernels | `_accel` |
| `observability` | Schur factor-graph gate, task observability, freshness & clock domains | `primitives`, `_accel` |
| `surface` | `RevisableSurfelMap`, `BoundedVoxelSlotGrid` (C11), planar/object meshes | `primitives`, `runtime`, `_accel` |
| `tracking` | `MultiviewRgbdBackend`, multi-view registration & gap recovery | `primitives`, `surface` |
| `volumetric` | `VolumetricEntityGraph`, `ObjectState3D` builder, `VolumetricClearanceField`, `PrecisionMating`, `DynamicTracker4D`, `RgbdVisualOdometryAdapter` | `primitives` |
| `spatial_state` | Authoritative MVCC `SceneStore` (Schema v2 + epoch-scoped articulation/view registries), immutable `SpatialSnapshot`, `SceneChange`, `wait_for_changes` | `protocol`, `primitives`, `observability`, `surface` |
| `spatial_relations` & `affordance` | Read-only spatial relation evaluators, articulation, layered 3D affordance route-A/catalog/B, `contact_verification` | `primitives`, `spatial_state`, `volumetric` |
| `spatial_runtime` | Single-scene `EvidenceSceneRuntime` engine + backward-compatible v3 shims | `contact_verification`, `observability`, `primitives`, `spatial_relations`, `spatial_state`, `surface`, `volumetric` |
| `service` *(L4)* | Multi-scene `SceneService` (single-owner runtime + evaluator + affordance + idempotency window) & `SceneHTTPServer` (TCP/Unix-socket + SHM/binary + SSE) | `protocol`, `client`, core state & perception layers |

---

## 3. Pillar 1: Unified 3D Volumetric Entity Graph & Automatic `pre -> post` `ObjectStateDelta`

### 3.1 Problem Solved
In v3.6.1, consumers must manually track entity coordinates, bind pixels per object, and invoke bespoke per-predicate helpers (`assess_region_containment`, `assess_entity_separation`) to know what physically changed across an action. Whenever an action simultaneously lifts, rotates, tilts, shifts support, or places an object inside a container — or disturbs a neighbor — the orchestrator has no unified, persistent 3D state representation or automatic `pre -> post` diff.

### 3.2 Data Structures

```python
@dataclass(frozen=True)
class EntityMaskHint2D:
    """Optional provenance-tagged 2D mask/box cue supplied by an upstream detector."""
    camera_id: str
    mask_bool_hw: np.ndarray | None = None          # HxW bool (preferred)
    bbox_xyxy: tuple[float, float, float, float] | None = None
    hint_id: str = ""
    source_id: str = "external_2d_detector"
    entity_id_hint: str | None = None               # Optional caller correlation ID
    confidence: float = 1.0


@dataclass(frozen=True)
class OrientedBox3D:
    """Right-handed 3D oriented bounding box in the scene frame."""
    center_xyz_m: tuple[float, float, float]
    extents_xyz_m: tuple[float, float, float]       # Full lengths (dx, dy, dz) along local axes
    rotation_3x3: tuple[tuple[float, float, float], ...]  # Columns = principal axes (e1, e2, e3), det=+1
    principal_axis_xyz: tuple[float, float, float]  # Dominant axis (unit vector, e.g. rod/bottle axis)
    up_alignment_cos: float                         # |principal_axis . +Z_world|


@dataclass(frozen=True)
class HeightDistribution3D:
    """Robust vertical profile relative to scene frame and local support plane."""
    z_min_m: float
    z_p10_m: float
    z_p50_m: float
    z_p90_m: float
    z_max_m: float
    support_plane_z_m: float | None
    clearance_above_support_m: float | None         # z_p10 - support_plane_z_m


@dataclass(frozen=True)
class VolumetricRelationEdge:
    """Directed physical relation edge in the 3D scene graph."""
    subject_id: str
    object_id: str                                  # Another entity_id or static plane id (e.g. "plane:0")
    relation: Literal["supported_by", "contained_in", "adjacent_contact"]
    confidence: float                               # [0, 1] geometric support ratio
    overlap_xy_ratio: float
    vertical_gap_m: float                           # Signed gap along support normal
    observability: Literal["verified", "partial", "unknown"]


@dataclass(frozen=True)
class ObjectState3D:
    """Persistent multi-view 3D volumetric entity state committed into SceneStore."""
    entity_id: str
    obb: OrientedBox3D
    height: HeightDistribution3D
    surface_ref: GeometryRef | None                 # Pinned ObjectSurface / surfel subset
    voxel_count: int
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    supported_by: tuple[str, ...]                   # Entity IDs or static plane IDs
    contained_in: tuple[str, ...]                   # Enclosing concave/container entity IDs
    visibility: Literal["verified", "partial", "occluded", "out_of_fov", "held", "unknown"]
    observing_camera_ids: tuple[str, ...]
    last_verified_cursor: SceneCursor | None
    provenance_sources: tuple[str, ...]             # e.g. ("rgbd:cam0", "rgbd:cam1", "mask:det_7")
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectStateDelta:
    """Evidence-gated geometric & relational diff for one entity across [before, after]."""
    entity_id: str
    before_cursor: SceneCursor
    after_cursor: SceneCursor
    delta_class: Literal[
        "stationary",
        "translated",
        "rotated",
        "translated_and_rotated",
        "lifted",
        "placed_on",
        "placed_in",
        "removed_from",
        "appeared",
        "disappeared_observed_free",
        "occluded_or_unobserved",
        "unknown",
    ]
    translation_xyz_m: tuple[float, float, float] | None
    translation_norm_m: float | None
    rotation_angle_deg: float | None
    tilt_change_deg: float | None                   # Change in principal-axis elevation
    height_p50_delta_m: float | None
    support_added: tuple[str, ...]
    support_removed: tuple[str, ...]
    containment_added: tuple[str, ...]
    containment_removed: tuple[str, ...]
    before_visibility: str
    after_visibility: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneStateDiff:
    """Complete pre->post spatial diff emitted by EvidenceSceneRuntime.compute_scene_delta."""
    before_cursor: SceneCursor
    after_cursor: SceneCursor
    entity_deltas: Mapping[str, ObjectStateDelta]
    changed_entity_ids: tuple[str, ...]
    unobserved_entity_ids: tuple[str, ...]
    support_edges_added: tuple[VolumetricRelationEdge, ...]
    support_edges_removed: tuple[VolumetricRelationEdge, ...]
    latency_ms: float
```

### 3.3 Core Algorithm & API Signatures

```python
# Committed automatically during ingest_frames() (opt-in or default-on):
def ingest_frames(
    self,
    frames: Sequence[RGBDFrameInput],
    *,
    mask_hints: Sequence[EntityMaskHint2D] = (),
    station_xyyaw: Sequence[float] | None = None,
    enable_entity_graph: bool = True,
    enable_vo_alignment: bool = False,
    expected_cursor: SceneCursor | None = None,
) -> IngestReceipt: ...

# Read-only pre->post diff across any two retained revisions in the same epoch:
def compute_scene_delta(
    self,
    before_cursor: SceneCursor | Mapping[str, Any],
    after_cursor: SceneCursor | Mapping[str, Any] | None = None,
    *,
    entity_ids: Sequence[str] | None = None,
    translation_threshold_m: float = 0.012,
    rotation_threshold_deg: float = 8.0,
    lift_threshold_m: float = 0.015,
) -> SceneStateDiff: ...
```

**Fusion & Association Pipeline**:
1. **Multi-plane static background modeling**: Reuse `persistent_multi_plane.py` to separate dominant horizontal/vertical static planes (`plane:0`, `plane:1`, ...) from foreground clusters (`grid_clustering.py` with `exclude_mask` robot filtering).
2. **Mask-optional multi-view clustering**:
   - *Mask-free mode*: 3D connected-component voxel clustering (`voxel_size=6–8 mm`) above support planes, merged across calibrated cameras by 3D voxel IoU + Lab consistency.
   - *Mask-assisted mode*: Upstream `EntityMaskHint2D` masks are back-projected with MAD outlier rejection and intersected across views (multi-view mask ray corroboration), allowing clean splitting of touching objects without any VLM inside EvidenceScene.
3. **OBB & Relation Extraction**: Minimum-area 2D convex hull in the dominant support plane + vertical `[p05, p95]` quantile span (with full 3D PCA fallback for tilted/airborne objects) yields stable `OrientedBox3D` even under partial single-side viewing.
   - `supported_by(A, B)`: `overlap_xy(A, B) >= 0.25` and `|z_p05(A) - z_p95(B)| <= 0.018 m` with observed surface continuity.
   - `contained_in(A, C)`: `centroid_xy(A)` inside concave rim polygon / inner cavity of `C` (reusing `affordance.detect_hollow_rim_geometry`), `z_p10(A) >= z_floor(C) - 0.015 m`, and `z_p50(A) <= z_rim(C) + 0.025 m`.
4. **Honest `pre -> post` Delta Gating**:
   - If an entity is occluded or out-of-FOV in `after_cursor`, `compute_scene_delta` emits `delta_class="occluded_or_unobserved"` — **never** `"disappeared_observed_free"`.
   - `"disappeared_observed_free"` requires positive calibrated depth-ray penetration through the prior OBB core with multi-view conflict arbitration (matching v3.6.1's conservative rule).

### 3.4 Accuracy & Latency Targets (Pillar 1)
- **OBB centroid RMSE**: ≤ 4.0 mm (objects ≥ 3 cm, ≥ 2 views) / ≤ 7.0 mm (single view).
- **OBB extent RMSE**: ≤ 8.0 mm on visible axes (unobserved back-face flagged in `metrics["backface_observed"] = False`).
- **Support / containment edge precision**: ≥ 97%, false-disappearance rate ≤ 0.5% under occlusion.
- **Latency**: Entity graph update p50 ≤ 6.0 ms / p95 ≤ 15.0 ms (CPU, ≤ 16 active objects); `compute_scene_delta` p50 ≤ 0.8 ms / p95 ≤ 2.0 ms.

---

## 4. Pillar 2: Multi-Frame 3D Swept Collision & Clearance Field

### 4.1 Problem Solved
Manipulation trajectories routinely traverse non-vertical paths near hinged doors/flaps, overhead cabinets, curved tubes, table ledges, and neighboring clutter while carrying a grasped object. v3.6.1's point/column checks cannot answer: *"If the tool capsule and held OBB sweep along these 3D waypoints, is the volume clear, blocked (and where), or unobserved?"*

### 4.2 Data Structures

```python
@dataclass(frozen=True)
class Capsule3D:
    """Rigid capsule expressed in the tool/effector local frame."""
    p0_local_m: tuple[float, float, float]
    p1_local_m: tuple[float, float, float]
    radius_m: float


@dataclass(frozen=True)
class SweptSegmentResult:
    """Clearance receipt for one segment [waypoints[i] -> waypoints[i+1]]."""
    segment_index: int
    status: Literal["clear", "blocked", "unknown"]
    min_clearance_m: float | None
    observed_free_ratio: float                      # Fraction of swept volume positively carved free
    occupied_voxel_count: int
    unobserved_voxel_count: int
    first_contact_xyz_m: tuple[float, float, float] | None
    blocking_entity_id: str | None


@dataclass(frozen=True)
class SweptCollisionVerdict:
    """Evidence-aware 3D swept collision & clearance verdict."""
    decision: Literal["clear", "blocked", "unknown"]
    cursor: SceneCursor
    safe_travel_fraction: float                     # [0.0, 1.0] along full polyline before block/unknown
    safe_travel_distance_m: float
    total_path_length_m: float
    min_clearance_m: float | None
    observed_free_ratio: float
    first_blocking_segment: int | None
    first_blocking_xyz_m: tuple[float, float, float] | None
    blocking_entity_id: str | None
    segments: tuple[SweptSegmentResult, ...]
    reobservation_hint: ReobservationHint | None
    latency_ms: float
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
```

### 4.3 Core Algorithm & API Signature

```python
def check_swept_clearance(
    self,
    waypoints: Sequence[np.ndarray | Sequence[float]],  # Sequence of 4x4 SE(3) or 3D xyz
    tool_capsule: Capsule3D | Sequence[Capsule3D],
    held_obb: OrientedBox3D | None = None,              # Expressed in tool/effector local frame
    *,
    cursor: SceneCursor | Mapping[str, Any] | None = None,
    step_m: float = 0.010,
    safety_margin_m: float = 0.008,
    exclude_entity_ids: Sequence[str] = (),             # e.g. grasped target / robot links
    unknown_policy: Literal["conservative", "allow_unknown_with_ratio"] = "conservative",
    min_observed_free_ratio: float = 0.85,
) -> SweptCollisionVerdict: ...
```

**Dual-Layer Tri-State Field (`VolumetricClearanceField`)**:
1. **Occupied Surface Layer**: Built directly atop `BoundedVoxelSlotGrid` (`voxel_size=6–8 mm`, C11 `_native.c` acceleration) merged with `PersistentPlanarSurfaceReconstructor` planes and `ObjectState3D` surfels, excluding voxels belonging to `exclude_entity_ids` (and masked robot pixels from `exclude_mask`).
2. **Tri-State Distance & Free-Space Carving**:
   - Every swept capsule / held-OBB sample along `waypoints` (interpolated at `step_m` in translation and SLERP in rotation) queries:
     1. Exact point-to-occupied-voxel distance (via KD-tree / C11 hashed voxel neighborhood lookup within `radius + safety_margin_m + 3 cm`) -> immediate `"blocked"` if `clearance < safety_margin_m`, returning the exact `first_blocking_xyz_m` and owning `blocking_entity_id` (if mapped to an `ObjectState3D`).
     2. **Positive Free-Space Verification**: For non-occupied swept samples, check cached multi-frame ray-carved free-space bitgrid (updated incrementally as depth frames arrive, invalidated on `physical_motion` / revision change) plus live multi-view `free_space_at_points` depth-ray check (`z_sample < z_depth - uncertainty_m` with `valid_mask`).
   - A sample is `observed_free` **only** when carved by ≥ 1 valid camera ray without conflicting occlusion; otherwise it is `unobserved`.
3. **Conservative Epistemic Arbitration**:
   - Any `"blocked"` segment immediately terminates `safe_travel_distance_m` before the collision and returns `decision="blocked"`.
   - Under `unknown_policy="conservative"` (default), if no block is found but `observed_free_ratio < min_observed_free_ratio` on any segment, `decision="unknown"` with `safe_travel_distance_m` capped at the last verified-free waypoint and a read-only `ReobservationHint` targeting the centroid of the largest unobserved swept pocket.

### 4.4 Accuracy & Latency Targets (Pillar 2)
- **Obstacle detection recall**: ≥ 99.0% for solid obstacles ≥ 15 mm thick visible in ≥ 1 camera; ≥ 96.0% for thin 8–15 mm walls/flaps when fused with Pillar 3.
- **False-block rate in genuinely free corridors**: ≤ 2.0% (with `safety_margin_m=8 mm` and robot `exclude_mask` supplied).
- **Zero silent free-space hallucination**: 100% of fully occluded obstacle pockets return `"unknown"` (never `"clear"`).
- **Latency**: Incremental field update per RGB-D bundle p50 ≤ 3.0 ms; 20-waypoint swept check (0.6 m path, 10 mm step) p50 ≤ 2.0 ms / p95 ≤ 5.0 ms (C11/NumPy vectorized).

---

## 5. Pillar 3: Sub-Centimeter (`1–15 mm`) Bimodal Foreground & Precision Mating Geometry

### 5.1 Problem Solved
Standard 8–10 mm voxelization and 5×5 median depth patches fail on millimeter-scale structures: thin rods/handles (3–10 mm diameter), bowl/cup rims (2–6 mm walls), thin flaps, narrow slots, and tight peg-in-hole clearances (1–5 mm). Even in `assess_local_roi_change` (v3.6.1), a 3 cm sphere around a 4 mm rod contains far more background tabletop pixels than foreground pixels if depth quantiles are mixed.

### 5.2 Data Structures

```python
@dataclass(frozen=True)
class BimodalForegroundProfile:
    """Foreground/background depth separation inside a small 3D ROI sphere."""
    roi_center_xyz_m: tuple[float, float, float]
    radius_m: float
    cursor: SceneCursor
    is_bimodal: bool
    foreground_depth_range_m: tuple[float, float] | None
    background_depth_median_m: float | None
    fg_bg_separation_m: float | None
    foreground_points_xyz_m: np.ndarray             # (N, 3) float64 isolated world points
    foreground_normals_xyz: np.ndarray | None       # (N, 3) float64 local surface normals
    foreground_pixel_count: int
    observing_camera_ids: tuple[str, ...]
    observability: Literal["sufficient", "weak_signal", "occluded", "unknown"]
    reason: str


@dataclass(frozen=True)
class PrecisionFeature3D:
    """Sub-centimeter geometric primitive extracted from bimodal foreground points."""
    kind: Literal["thin_rod", "thin_wall", "rim_ring", "bore_hole", "slot_groove", "planar_ledge"]
    center_xyz_m: tuple[float, float, float]
    axis_unit_xyz: tuple[float, float, float]       # Rod axis / hole axis / wall normal / rim normal
    secondary_axis_xyz: tuple[float, float, float] | None  # Slot direction or wall tangent
    primary_size_m: float                           # Diameter (rod/hole/rim) or thickness (wall) or width (slot)
    secondary_size_m: float | None                  # Length (rod/slot) or cavity depth (bore/rim)
    fit_rmse_m: float
    inlier_count: int
    observability: Literal["verified", "partial", "unknown"]
    cursor: SceneCursor
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MatingAlignmentVerdict:
    """Coaxiality, slot alignment, and tool/peg insertion depth verification."""
    decision: Literal["aligned", "misaligned", "seated", "blocked", "unknown"]
    cursor: SceneCursor
    radial_offset_m: float | None                   # Perpendicular axis offset at mating entry plane
    lateral_error_xy_m: tuple[float, float] | None  # Decomposed in female feature local frame
    axial_tilt_deg: float | None                    # Angle between male and female axes
    insertion_depth_m: float | None                 # Signed axial depth past entry rim (+ = inserted)
    estimated_clearance_m: float | None             # (female_size - male_size) / 2
    contact_corroboration: str | None               # Optional cross-check with contact_verification.v1
    reobservation_hint: ReobservationHint | None
    latency_ms: float
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
```

### 5.3 Core Algorithms & API Signatures

```python
def extract_bimodal_foreground(
    self,
    roi_center_xyz_m: Sequence[float],
    radius_m: float,
    *,
    cursor: SceneCursor | Mapping[str, Any] | None = None,
    camera_ids: Sequence[str] | None = None,
    min_separation_m: float = 0.004,
    min_foreground_pixels: int = 12,
) -> BimodalForegroundProfile: ...

def measure_precision_feature(
    self,
    roi_center_xyz_m: Sequence[float],
    radius_m: float,
    *,
    expected_kind: Literal["thin_rod", "thin_wall", "rim_ring", "bore_hole", "slot_groove", "planar_ledge"] | None = None,
    cursor: SceneCursor | Mapping[str, Any] | None = None,
    camera_ids: Sequence[str] | None = None,
) -> PrecisionFeature3D | None: ...

def assess_mating_alignment(
    self,
    male_pose_or_feature: PrecisionFeature3D | Mapping[str, Any],
    female_feature_or_roi: PrecisionFeature3D | tuple[Sequence[float], float],
    *,
    cursor: SceneCursor | Mapping[str, Any] | None = None,
    max_radial_error_m: float = 0.003,
    max_tilt_deg: float = 4.0,
    target_insertion_depth_m: float | None = None,
    depth_tolerance_m: float = 0.0025,
    contact_receipt: ContactObservationInput | Mapping[str, Any] | None = None,
) -> MatingAlignmentVerdict: ...
```

**Algorithmic Design**:
1. **Per-View Sub-Pixel Bimodal Foreground Separation (`extract_bimodal_foreground`)**:
   - Project the 3D ROI sphere `(center, radius_m)` at full native pixel resolution (`stride=1`, no downsampling, respecting `valid_mask` and `exclude_mask`).
   - Run 1D weighted Otsu / 2-component MAD split on camera-frame depth `z` inside the projected disk (after discarding pixels strictly in front of the ROI sphere as foreground occluders).
   - If `z_bg - z_fg >= min_separation_m` (default `4 mm`) and the foreground mode lies inside the 3D sphere `||p - c|| <= radius_m + 6 mm`, retain **only** foreground pixels; discard depth-discontinuity flying pixels using a 3×3 gradient filter (`|∇z| <= 4 mm/px`).
   - Fuse foreground points across cameras via 2 mm micro-voxel deduplication and reject any point contradicted by another camera's `observed_free` ray.
2. **Precision Primitive Fitting (`measure_precision_feature`)**:
   - `thin_rod`: 3D RANSAC cylinder / PCA spine fit on isolated foreground points, cross-checked against multi-view silhouette width to avoid over-estimating diameter from grazing depth bias.
   - `thin_wall` / `planar_ledge`: Dual-sided normal-aware plane fit + thickness estimate when both faces are observed (explicitly reporting `observability="partial"` if only one face is seen).
   - `rim_ring` / `bore_hole`: Top-plane rim extraction + RANSAC circle fit + interior depth-drop verification (`z_interior > z_rim + 4 mm` along bore axis) to distinguish genuine holes/cavities from flat dark circles.
   - `slot_groove`: Dual parallel rim edge extraction + recessed floor depth verification along the groove centerline.
3. **Mating Alignment & Depth Verification (`assess_mating_alignment`)**:
   - Projects male axis into the female entry plane to compute exact `radial_offset_m`, `lateral_error_xy_m`, `axial_tilt_deg`, and `insertion_depth_m`.
   - When `contact_receipt` is supplied, invokes `contact_verification.v1` to distinguish `"seated"` (axial depth within tolerance + `confirmed_surface_contact`) from `"blocked"` (shallow depth + preload contact at rim lip = jamming/misalignment!).
   - When the mating seam is occluded by the gripper/tool, strictly returns `decision="unknown"` rather than extrapolating insertion depth from vision alone.

### 5.4 Accuracy & Latency Targets (Pillar 3)
- **Thin feature localization (1–15 mm features at 0.35–0.70 m wrist/close-cam range)**: lateral center RMSE ≤ 1.5 mm, thickness/diameter RMSE ≤ 2.0 mm.
- **Mating alignment**: radial offset error ≤ 1.5 mm, coaxial tilt error ≤ 2.0°, insertion depth RMSE ≤ 2.0 mm (when unoccluded).
- **Background bleed rejection**: 0% false positives when background behind a 4 mm rod shifts by ±5 cm or changes texture completely.
- **Latency**: `extract_bimodal_foreground` p50 ≤ 1.8 ms; `measure_precision_feature` p50 ≤ 2.5 ms; `assess_mating_alignment` p50 ≤ 3.5 ms / p95 ≤ 8.0 ms (CPU).

---

## 6. Pillar 4: True 4D Cross-Time Entity Tracking & Ground-Truth-Free RGB-D Visual Odometry

### 6.1 Problem Solved
Real manipulation fails in the gaps *between* static snapshots: objects roll/tip after release, slip out of grippers mid-transport, re-appear after arm/door occlusion, or are viewed from mobile bases / wrist cameras whose kinematics or odometry drift by centimeters when no simulator ground-truth camera pose exists.

### 6.2 Data Structures

```python
@dataclass(frozen=True)
class TrackSample4D:
    """One timestamped state sample in an entity's bounded 4D trajectory."""
    revision: int
    observation_ns: int | None
    sensor_clock_id: str | None
    centroid_xyz_m: tuple[float, float, float]
    velocity_xyz_mps: tuple[float, float, float] | None
    obb_extents_xyz_m: tuple[float, float, float] | None
    lifecycle_state: str
    observing_camera_id: str | None


@dataclass(frozen=True)
class DynamicEvent4D:
    """Typed cross-time physical event emitted into SceneStore history."""
    event_id: str
    entity_id: str
    kind: Literal[
        "post_release_motion",
        "post_release_settled",
        "mid_flight_drop",
        "occlusion_reentry",
        "intruder_interference",
        "external_perturbation",
    ]
    cursor: SceneCursor
    observation_ns: int | None
    displacement_m: float | None
    speed_mps: float | None
    location_xyz_m: tuple[float, float, float] | None
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EntityTrack4D:
    """Authoritative 4D entity track stored inside SpatialSnapshot."""
    entity_id: str
    samples: tuple[TrackSample4D, ...]              # Bounded ring buffer (default cap = 64)
    current_velocity_xyz_mps: tuple[float, float, float] | None
    is_settling: bool                               # True while post-release speed > settle_threshold
    recent_events: tuple[DynamicEvent4D, ...]       # Bounded recent events (default cap = 16)


@dataclass(frozen=True)
class VOFrameAlignment:
    """Observability-gated RGB-D visual odometry alignment receipt for one camera frame."""
    camera_id: str
    method: Literal["known_extrinsics", "rgbd_icp_sift", "abstained"]
    world_from_camera_4x4: tuple[tuple[float, ...], ...] | None
    correction_delta_m: float | None
    correction_delta_deg: float | None
    inlier_count: int
    residual_rmse_m: float | None
    observability_status: Literal["sufficient", "insufficient", "unknown"]
    observability_rank: int | None                  # Schur rank in [0, 6]
    drift_bound_m: float | None
    reason: str
```

### 6.3 Integrating `DynamicEntityTracker` into `SceneStore` Lifecycle

In v4.0.0, `DynamicEntityTracker` (`dynamic_tracking.py`) is promoted from a standalone sidecar into a first-class producer wired directly into `SceneStore`:

1. **Unified Lifecycle + 4D State Machine**:
   - Extends `ENTITY_LIFECYCLE_STATES` additively with `"post_release_settling"` (optional transition when `mark_entity_released` is called; all v3.6.1 states remain valid).
   - **Post-release roll / slip detection**: After release, consecutive streaming `track_step(...)` frames monitor `||v||` and displacement from release anchor. If displacement exceeds `0.015 m` or speed exceeds `0.03 m/s`, EvidenceScene emits `DynamicEvent4D(kind="post_release_motion")` into `SceneStore` (`cause="physical_motion"`), updates `ObjectState3D` & `EntityLifecycleRecord`, and marks `"post_release_settled"` only after velocity decays below `0.008 m/s` for ≥ 2 consecutive observations.
   - **Mid-flight drop detection**: While `lifecycle_state == "held_by_effector"`, `track_step` runs fast ROI wrist/external-camera in-gripper verification (reusing `DynamicEntityTracker.track_entity` + intruder masking). If the object disappears from the gripper (`observed_free` inside effector ROI) AND/OR re-appears on the support plane below, emits `DynamicEvent4D(kind="mid_flight_drop")`, clears `held_by_effector`, and updates the entity's verified or `unknown` location honestly.
   - **Occlusion re-entry & anti-aliasing**: When an entity transitions from `occluded` or `remembered_out_of_fov` back into view, re-identification requires **both** Lab appearance similarity (`>= 0.60`, matching v3.6.1) **and** 3D OBB geometry similarity (`>= 0.60`, reusing `dynamic_tracking._geometry_similarity`) before emitting `occlusion_reentry`. Foreign objects at the old location are rejected as `unknown` instead of silently hijacking the entity ID.
2. **Ground-Truth-Free RGB-D Visual Odometry (`RgbdVisualOdometryAdapter`)**:
   - Reuses existing tested EvidenceScene tracking modules (`evidencescene/tracking/_sift_background_matches.py`, `_multiview_registration.py`, `_multiview_cuda.py`, and `observability/factor_graph_observability.py`) with **zero new heavy dependencies**.
   - Input contract on `RGBDFrameInput`: adds optional `pose_source: Literal["calibrated_known", "noisy_odometry", "unknown"] = "calibrated_known"`.
     - When `"calibrated_known"` (default): zero VO overhead — preserves exact v3.6.1 latency and determinism.
     - When `"noisy_odometry"` or `"unknown"`: extracts static-background RGB-D keypoints (masking dynamic foreground objects and `exclude_mask` robot links), computes initial SE(3) via RANSAC + point-to-plane ICP against the committed static `MeasuredSurface` / `BoundedVoxelSlotGrid`, and runs the **Schur observability rank gate (`evaluate_schur_observability_gate`)**.
     - **Strict Abstention**: If `observability_rank < 6` (e.g., camera staring at a blank wall or featureless tabletop) or inliers fall below threshold, `VOFrameAlignment` returns `method="abstained"`, `observability_status="insufficient"` — the frame is **not** fused into the static map, preventing map corruption and drift cascades!

### 6.4 Core API Signatures

```python
def track_step(
    self,
    frames: Sequence[RGBDFrameInput],
    *,
    entity_ids: Sequence[str] | None = None,
    effector_poses_world: Mapping[str, np.ndarray] | None = None,
    detect_intruders: bool = True,
    expected_cursor: SceneCursor | None = None,
) -> TrackingStepReceipt: ...  # Contains updated cursor, per-entity EntityTrack4D, DynamicEvent4D list, IntruderDetectionVerdict

def get_entity_track(
    self,
    entity_id: str,
    *,
    expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
) -> EntityTrack4D | None: ...
```

### 6.5 Accuracy & Latency Targets (Pillar 4)
- **Fast-path `track_step` (ROI tracking + intruder check + `SceneStore` commit)**: p50 ≤ 4.0 ms / p95 ≤ 9.0 ms on CPU (≥ 30 Hz closed-loop budget).
- **Post-release roll & mid-flight drop detection**: detection latency ≤ 2 frames, recall ≥ 96%, false-drop rate ≤ 1% during normal transport.
- **Occlusion re-entry**: ID preservation ≥ 95% after ≤ 5 s full occlusion; foreign-object rejection ≥ 98%.
- **RGB-D VO alignment (textured/structured static scene)**: per-step translation RMSE ≤ 5.0 mm, rotation RMSE ≤ 1.0°, rank-deficient abstention precision = 100%; p50 ≤ 12 ms (CPU) / ≤ 4 ms (CUDA).

---

## 7. Pillar 5: Single Authoritative `SceneStore` (Schema v2) & Unified `EvidenceSceneRuntime`

### 7.1 Eliminating Dual-Track State Permanently
In v3.6.1, `SpatialRelationEvaluator` owns `_records_by_cursor`, `_bound_entities`, `_affordance_anchors`, and `_articulation_baselines`, while `EvidenceSceneRuntime` owns `SceneStore`, `_rgbd_views_by_cursor`, and `RevisableSurfelMap`. In v4.0.0:

1. **Single Authoritative `SceneStore` (Schema v2)**:
   - `SpatialSnapshot` advances to `schema_version = 2` as a **strictly additive superset** of Schema v1:
     - Retains all v1 fields unchanged (`cursor`, `frame_id`, `published_at`, `publication_clock_id`, `surfaces`, `entity_poses`, `semantic_views`, `retired_entities`, `unavailable_poses`, `past_semantic_views`, `evicted_semantic_views`, `selected_point`, `entity_lifecycles`).
     - Adds immutable, version-pinned v2 fields:
       - `entity_states_3d: Mapping[str, ObjectState3D]`
       - `relation_edges: tuple[VolumetricRelationEdge, ...]`
       - `entity_tracks_4d: Mapping[str, EntityTrack4D]`
       - `clearance_field_ref: GeometryRef | None`
       - `affordance_anchors: Mapping[str, MeasuredAffordanceAnchor]`
       - `vo_alignments: Mapping[str, VOFrameAlignment]`
   - **Batched Atomic Transaction (`SceneStore.commit_bundle`)**: Replaces multi-revision per-entity loops (e.g. `_refresh_entity_lifecycles` emitting N revisions for N entities in v3.6.1) with a **single atomic revision** per perception tick (`cursor.revision += 1`) that commits surfaces, entity states, lifecycles, 4D tracks, and clearance field updates together, with one `SceneChange` batch record and deterministic `changes_since(cursor)`.
2. **Stateful Spatial State Service (`SceneService` / `SceneHTTPServer` / `SceneClient`)**:
   - Extends single-scene `EvidenceSceneRuntime` into a multi-scene stateful service (`docs/architecture/evidencescene-service-architecture.md`) where each managed scene owns ONE `EvidenceSceneRuntime`, ONE `SpatialRelationEvaluator`, and ONE `AffordanceAnalyzer` over the same `SceneStore` (including epoch-scoped prismatic/revolute articulation baselines cleared atomically on `reset()`).
   - Exposes four orthogonal role-scoped planes (`scene.writer`, strictly read-only `scene.queries`, `scene.viewer`, and reactive `scene.watcher`) through a thin, zero-heavy-dep `SceneClient` working identically in-process (`LocalTransport`, zero-copy) and out-of-process (`evidencescene serve` over TCP/Unix-socket with POSIX SHM / raw binary RGB-D framing and SSE watch streams).
   - All read-only queries accept explicit consistency modes (`latest`, historical `at_cursor`, or strict HEAD `expected_cursor` -> `RevisionConflict`) and execute lock-free against immutable `SpatialSnapshot` + pinned versioned geometry handles; write commands support bounded `transaction_id` idempotency.
   - Bounded memory caps enforced uniformly on `entity_states_3d`, `entity_tracks_4d` sample rings, `clearance_field` slots, and retained `rgbd_views_by_cursor` (default sliding window = 32 revisions / 96 MiB, configurable).

---

## 8. Backward Compatibility & Migration Plan (`v3.6.1` -> `v4.0.0`)

Zero breaking changes for existing SIRA / third-party callers during the `v4.0` release cycle:

| Existing v3.x API | v4.0.0 Behavior | Removal Horizon |
| --- | --- | --- |
| `SceneStore` Schema v1 fields & `changes_since()` | 100% preserved; `SpatialSnapshot` adds optional v2 fields with empty defaults (`MappingProxyType({})`, `()`) | Never removed in v4.x |
| `SpatialRelationEvaluator` (`spatial_relations.py`) | Retained as a thin facade backed by an internal or caller-injected `EvidenceSceneRuntime` / `SceneStore`; zero duplicate state caches | Soft deprecation (`PendingDeprecationWarning`) no earlier than `v4.2` |
| `DynamicEntityTracker` (`dynamic_tracking.py`) | Retained as a thin wrapper forwarding to `EvidenceSceneRuntime.track_step` when attached to a runtime, or standalone when constructed bare | Soft deprecation no earlier than `v4.2` |
| `contact_verification.v1` (`verify_contact_against_snapshot`, `verify_contact_against_evaluator`) | 100% unchanged contract; also exposed as `runtime.verify_contact(...)` and optionally consumed by `assess_mating_alignment` | Stable contract (`v1`) |
| `v3.6.1` APIs (`EntityLifecycleRecord`, `project_active_entities`, `assess_local_roi_change`, `exclude_mask`, `assess_prismatic_articulation`, `assess_revolute_articulation`) | 100% signature-compatible; `assess_local_roi_change` internally benefits from Pillar 3 bimodal foreground isolation when `radius_m <= 0.05` | Stable in v4.x |
| `EvidenceSceneRuntime.ingest_rgbd_bundle(...)` | Retained as alias forwarding to `ingest_frames(...)` with `enable_entity_graph=False` by default for callers expecting v3 payload shape, or opt-in flag | Stable in v4.x |

---

## 9. Phased Rollout & Verification Gate

No v4 code will be written until this RFC is approved. Upon sign-off, development proceeds in **4 independently mergeable, test-gated milestones**:

| Milestone | Scope | Exit Gate |
| --- | --- | --- |
| **M1 (`v4.0.0-alpha.1`)** | Pillar 5: `SceneStore` Schema v2 (`commit_bundle`), unified `EvidenceSceneRuntime`, zero-duplication `SpatialRelationEvaluator` shim, subpackage DAG refactor | Full v3.6.1 regression suite (`285+ passed`), zero `SpatialRelationEvaluator` private state caches, `tools/check_arch.py` strict DAG pass, atomic multi-entity `changes_since()` tests |
| **M2 (`v4.0.0-alpha.2`)** | Pillar 1: `VolumetricEntityGraph`, `ObjectState3D`, support/containment edges, automatic `compute_scene_delta` (`pre -> post`) | Synthetic + multi-view adversarial tests (occlusion, clutter, nested containers, touching objects, mask-free vs mask-assisted), p50 ≤ 6 ms update / ≤ 0.8 ms diff |
| **M3 (`v4.0.0-beta.1`)** | Pillars 2 & 3: `VolumetricClearanceField` + `check_swept_clearance` (C11 accelerated), `extract_bimodal_foreground`, `measure_precision_feature`, `assess_mating_alignment` | Adversarial swept tests (overhead flaps, curved obstacles, hidden-pocket `unknown` gate, held-OBB rotation) + 1–15 mm rod/rim/bore/slot synthetic & noisy depth suites, latency receipts |
| **M4 (`v4.0.0`)** | Pillar 4: `DynamicTracker4D` unified into `SceneStore`, `RgbdVisualOdometryAdapter` (Schur-gated), full end-to-end integration & docs | Post-release roll, mid-flight drop, occlusion re-entry, foreign-object rejection, featureless-wall VO abstention, plus hardware-in-the-loop / live multi-domain verification receipts |

### Mandatory Adversarial Test Matrix (Non-Negotiable Before Release)
1. **Epistemic Honesty**: Hidden obstacle behind an occluder along a swept path MUST return `decision="unknown"` (never `"clear"`); occluded mating seam MUST return `"unknown"` (never `"seated"`).
2. **Sub-cm Background Immunity**: 4 mm rod / 3 mm rim with background shifting ±50 mm and flipping color MUST achieve ≤ 1.5 mm center drift and 0% false change detection.
3. **Single-Source Atomic Consistency**: Multi-entity tick emits exactly 1 `SceneStore` revision; concurrent readers on old cursors see immutable snapshots; `changes_since()` replays every delta with zero gaps.
4. **VO Rank-Deficiency Safety**: Pure-planar/featureless camera frames MUST trigger Schur abstention (`method="abstained"`) without poisoning committed surfels or entity poses.
5. **Cross-Domain Purity Audit**: Static AST check (`tools/check_arch.py`) + grep audit proving zero VLM/LLM/benchmark/simulator imports across the entire `evidencescene` package.

---

## 10. Open Design Decisions for Sign-Off

Before kicking off **M1**, please confirm preferences on these four design choices:

1. **`SpatialSnapshot` Schema Version**: Confirm bumping `schema_version` from `1` to `2` with strictly additive fields (defaulting empty for v1 producers) vs keeping `schema_version = 1` with optional extension blocks. *(Recommended: `schema_version = 2` with v1-compatible defaults, matching `docs/architecture/evidencescene-v3.md §8`.)*
2. **`check_swept_clearance` Default `unknown_policy`**: Confirm defaulting to `"conservative"` (unobserved swept volume caps `safe_travel_distance_m` and returns `decision="unknown"` + `ReobservationHint`) rather than allowing callers to ignore unobserved pockets by default. *(Recommended: `"conservative"`.)*
3. **RGB-D VO Dependency Budget**: Confirm building `RgbdVisualOdometryAdapter` strictly on existing `numpy`/`scipy`/`opencv` + optional `_multiview_cuda` (zero new heavy packages like Open3D) with an optional pluggable `ExternalVOEstimator` protocol for future backends. *(Recommended: zero new mandatory dependencies.)*
4. **Milestone Execution Order**: Confirm `M1 (Pillar 5 Store/Facade) -> M2 (Pillar 1 Entity Graph/Delta) -> M3 (Pillars 2 & 3 Clearance + Sub-cm Mating) -> M4 (Pillar 4 4D Track + VO)` so every subsequent pillar lands cleanly on the single authoritative `SceneStore` without any temporary glue code.
