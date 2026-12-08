# Measured and persistent surface meshes

This guide documents the reconstruction surface APIs (`evidencescene.surface`). For the stateful multi-client spatial state service architecture and Python SDK APIs, see [the service architecture specification](architecture/evidencescene-service-architecture.md) and [the Python SDK quickstart](python-quickstart.md).

EvidenceScene reconstructs local triangle topology from measured surface
samples. This is a library capability, independent of host applications, robot models,
simulation coordinates, browser rendering, and transport schemas.

## Inputs and ownership

The caller supplies samples from its existing calibrated RGB-D or tracked surface
owner. All APIs preserve input vertex positions and RGB exactly, return their
original `source_indices`, and carry the caller's frame, observation ID, and
sensor timestamp. The APIs do not run a second pose estimator, table detector,
tracker, or persistent world map. They do not promote a shadow pose owner.

`reconstruct_planar_surface` accepts an already measured plane (`n @ p + d = 0`)
and its support/error evidence. It works for arbitrary orientations, including
vertical planes, rather than assuming a fixed table height or robot frame. Its
tangent grid is internal indexing only. It never projects vertices onto an ideal
plane or replaces measured colors with a constant material.

`reconstruct_organized_surface` accepts one camera's already registered and
backprojected samples with original pixel coordinates. It supports curved and
nonplanar surfaces using image adjacency without flattening them. It does not
backproject again or merge unrelated cameras. For dense images, use `pixel_step`
to select a bounded regular lattice; e.g. 4 for a 640×360 source.

`reconstruct_rgbd_surface` is the camera-local convenience API: it reuses the
library's existing masked-depth backprojection for already registered RGB-D and
rectified intrinsics, then applies the organized topology builder. Its source
indices refer to row-major flattened input pixels. It requires no robot/world
transform and does not infer one.

## Usage

```python
from evidencescene.surface import reconstruct_rgbd_surface

mesh = reconstruct_rgbd_surface(
    depth_m, rgb_u8, camera_matrix,
    coordinate_frame="camera/head", timestamp_ns=frame.timestamp_ns,
    source_id="recording/head/42", pixel_step=4,
)
```


```python
from evidencescene.surface import SurfaceMeshConfig, reconstruct_planar_surface

mesh = reconstruct_planar_surface(
    points_m, colors_rgb_u8,
    plane_normal=owner_plane.normal,
    plane_offset_m=owner_plane.offset_m,
    plane_support_count=owner_plane.inlier_count,
    plane_rmse_m=owner_plane.rmse_m,
    coordinate_frame="camera/head",  # same frame as points and plane
    timestamp_ns=frame.timestamp_ns,
    source_id="recording/head/42",
    config=SurfaceMeshConfig(cell_size_m=0.008, maximum_edge_m=0.024),
)
if mesh.ready:
    render(mesh.vertices_m, mesh.colors_rgb_u8, mesh.triangles)
else:
    show_unavailable(mesh.reason)
```

For curved surfaces:

```python
from evidencescene.surface import reconstruct_organized_surface

mesh = reconstruct_organized_surface(
    points_m, colors_rgb_u8, pixels_uv=original_pixel_coordinates,
    image_shape=(360, 640), pixel_step=4,
    coordinate_frame="camera/head", timestamp_ns=frame.timestamp_ns,
    source_id="recording/head/42",
)
```

## Guarantees and limits

- Four occupied neighboring cells/pixels are required for a quad. No convex hull,
  boundary extrapolation, morphological dilation, or hole filling.
- Triangle edges must meet the metric distance limit. Planar meshes additionally
  gate plane residual and normal displacement. Raised objects and depth jumps
  beyond those limits do not join the plane.
- Nonfinite samples are excluded; source indices still refer to the original
  array. Malformed inputs raise `ValueError`. Missing/weak plane evidence,
  insufficient support, or exceeded budgets return an empty mesh with a reason.
- Dense grid and vertex allocations are bounded. Output arrays do not alias the
  input and are read-only. No temporal state is retained.
- Triangle interiors are **local interpolation**, not independently measured
  geometry. Gaps smaller than the sampling cell/stride cannot be resolved by
  topology alone. Meshes are not necessarily watertight or safe for collision
  checking. Curved mesh normals follow pixel winding, not guaranteed outward
  orientation. Clients must handle freshness using the sensor timestamp.
- This release adds topology, normals, area/edge metrics, and provenance. It does
  **not** claim improved pose accuracy, new unseen-surface recovery, photorealistic
  texture reconstruction, or a new production pose-owner cutover.

## Persistent static planar surfaces

`PersistentPlanarSurfaceReconstructor` extends the per-observation planar mesh
primitives to integrate calibrated RGB-D frames (`integrate_rgbd`) or
pre-registered common-frame point clouds (`integrate_points`) across changing
viewpoints and temporary occlusions.

- **Inputs**: `observation_id`, sensor `timestamp_ns`, `coordinate_frame`,
  camera intrinsics + `frame_from_camera` SE(3) transform, measured plane
  evidence, optional `camera_id`, and caller-provided `include_mask` /
  `exclude_mask` for excluding moving objects and robot links.
- **Fusion, physics weighting, & anti-ghosting**: Uses a bounded sparse planar
  tangent-grid cell store with `32×32` dirty-tile incremental meshing, optional
  C11/SIMD kernels (`evidencescene._native`), multi-observation temporal
  corroboration (`min_observations_to_commit`), unconfirmed tentative cell
  expiry (`tentative_ttl_updates`), plane residual and grazing-angle gating,
  and free-space carving when later views clearly see behind a phantom cell
  (while preserving occluded static cells where foreground depth lies in front
  of the plane). By default (`weighting_mode="sensor_physics"`), calibrated
  observations weight geometry and RGB by $\cos\theta / z^2$ while attenuating
  near-saturated specular highlights (`specular_saturation_threshold`), falling
  back to uniform weights when camera poses are omitted or
  `weighting_mode="uniform"` is selected.
- **Snapshot versioning & freshness**: `snapshot()` returns a bounded, immutable
  `PersistentSurfaceSnapshot` with monotonic `version`, reset `epoch`, read-only
  mesh arrays (`vertices_m`, `colors_rgb_u8`, `triangles`, `face_normals`),
  per-vertex `vertex_observation_counts` and `vertex_last_observed_ns`, and
  bounded `contributing_observations` provenance. Snapshot age
  (`snapshot_created_monotonic_ns`, `snapshot_age_ns()`) and sensor-clock
  observation freshness (`latest_observation_timestamp_ns`,
  `newest_contributing_timestamp_ns`, `oldest_contributing_timestamp_ns`,
  `observation_freshness_ns()`) are reported separately.
- **Lifecycle, concurrency, & bounds**: All public methods and properties are
  synchronized with an internal `threading.RLock`, allowing a perception loop to
  integrate observations while another thread reads immutable snapshots. Duplicate
  `observation_id` calls with unchanged pose are idempotent no-ops
  (`duplicate_ignored`). Camera pose corrections within the bounded sliding
  revision window (`max_retained_observations`) subtract and re-integrate that
  observation (`correct_pose`, `correct_poses`); older compacted observations
  fail closed (`pose_correction_out_of_window`). Frame, per-camera calibration,
  and plane changes default to fail-closed `"reject"` (configurable to
  `"reset"`), and `reset()` clears all state while bumping `epoch` and
  `version`. Cell count (`max_cells`), archived weight (`max_cell_weight`),
  seen-ID tracking, and provenance history are all bounded for long sessions.

```python
from evidencescene.surface import (
    PersistentPlanarSurfaceConfig,
    PersistentPlanarSurfaceReconstructor,
    SurfaceMeshConfig,
)

recon = PersistentPlanarSurfaceReconstructor(
    config=PersistentPlanarSurfaceConfig(
        mesh=SurfaceMeshConfig(cell_size_m=0.008, maximum_edge_m=0.024),
        min_observations_to_commit=2,
        pixel_step=4,
    )
)
update = recon.integrate_rgbd(
    depth_m, rgb_u8, camera_matrix,
    frame_from_camera=frame_from_camera,
    plane_normal=owner_plane.normal,
    plane_offset_m=owner_plane.offset_m,
    plane_support_count=owner_plane.inlier_count,
    plane_rmse_m=owner_plane.rmse_m,
    coordinate_frame="table",
    timestamp_ns=frame.timestamp_ns,
    observation_id="head/0042",
    camera_id="head",
    exclude_mask=foreground_and_robot_mask,
)
snap = recon.snapshot(reference_timestamp_ns=frame.timestamp_ns)
if snap.ready:
    age_ns = snap.snapshot_age_ns()
    freshness = snap.observation_freshness_ns(frame.timestamp_ns)
```

## Multi-plane persistent static surfaces (2.4)

`PersistentMultiPlaneSurfaceReconstructor` coordinates up to `max_planes`
bounded `PersistentPlanarSurfaceReconstructor` instances (for example, a
horizontal countertop paired with a vertical backsplash or shelving tier):

- **Deterministic seam arbitration**: When multiple planes are observed in the
  same frame, overlapping seam samples are deterministically assigned to the
  single closest plane within `maximum_plane_residual_m` (with lexicographic
  `plane_id` tie-breaking within `seam_tie_tolerance_m`), preventing double-layer
  mesh overlap at corners while preserving per-plane free-space carving.
- **Unified versioned snapshot & synchronized lifecycle**: `snapshot()` returns
  an immutable `MultiPlaneSurfaceSnapshot` concatenating all ready plane meshes
  with per-vertex `vertex_plane_indices` and `triangle_plane_indices`, monotonic
  unified `version`/`epoch`, and per-plane `plane_snapshots`. `correct_pose()` /
  `correct_poses()` broadcast camera pose revisions across all registered
  planes, and `reset(plane_id=...)` supports both per-plane and global resets.

```python
from evidencescene.surface import (
    MultiPlaneSurfaceConfig,
    PersistentMultiPlaneSurfaceReconstructor,
    PlaneObservationSpec,
)

multi = PersistentMultiPlaneSurfaceReconstructor(config=MultiPlaneSurfaceConfig(max_planes=4))
multi.integrate_rgbd(
    depth_m, rgb_u8, camera_matrix,
    frame_from_camera=frame_from_camera,
    planes=[
        PlaneObservationSpec("table", table_normal, table_offset, table_support, table_rmse),
        PlaneObservationSpec("backsplash", wall_normal, wall_offset, wall_support, wall_rmse),
    ],
    coordinate_frame="workspace",
    timestamp_ns=frame.timestamp_ns,
    observation_id="head/0042",
    camera_id="head",
)
snap = multi.snapshot(reference_timestamp_ns=frame.timestamp_ns)
```

## Multi-plane discovery & binary mesh codec (2.5)

- `extract_measured_planes` sequentially extracts up to `max_planes` dominant
  measured planes from a calibrated 3D point cloud using C11-accelerated
  deterministic RANSAC (`fit_plane_ransac_fast`), returning
  `PlaneObservationSpec` objects ready for
  `PersistentMultiPlaneSurfaceReconstructor`.
- `encode_surface_mesh_binary` / `decode_surface_mesh_binary` serialize
  `MeasuredSurfaceMesh`, `PersistentSurfaceSnapshot`,
  `MultiPlaneSurfaceSnapshot` (including `vertex_plane_indices` and
  `triangle_plane_indices`), or compatible dicts into the 4-byte-aligned `ESTM`
  binary wire format (`uint16` quantized vertices via C11
  `estm_quantize_vertices_fast`, `uint8` RGB, adaptive `uint16`/`uint32`
  triangles) for compact, zero-copy WebGL and robotics transport.
- In `2.6`, `PersistentPlanarSurfaceReconstructor` additionally uses single-pass
  C11 hash-table mesh extraction (`planar_mesh_snapshot_ht_fast`) and zero-copy
  `float32` `integrate_points` fast paths for sub-millisecond snapshot
  materialization.
- In `2.7`, the native C11 extension adds portable runtime x86_64 SIMD dispatch
  (`AVX-512` / `AVX2` / scalar via `simd_isa()`), an L2-cache direct 2D grid
  aggregator in `planar_project_and_aggregate_fast` (eliminating hashing and
  struct sorting on bounded planar grids), 2/3-pass LSD radix sort for
  `encode_mask_rle_from_coords`, direct public `carve_free_space()` methods on
  both single-plane and multi-plane reconstructors (with zero-allocation
  unmasked carving), and the bounded incremental streaming primitive
  `BoundedVoxelSlotGrid` (`voxel_slot_grid_step_fast`).
- In `2.8`, `PersistentPlanarSurfaceConfig` adds `retain_camera_points: bool = True`
  and `planar_project_and_aggregate_fast` accepts an optional 1-D boolean
  `selected_mask` directly in C11 (avoiding masked point/RGB copies and
  camera-frame back-transforms on streaming pipelines that do not invoke
  `correct_pose`), `RevisableSurfelMap` adds native multi-view per-voxel RGB
  fusion (`(camera, points, colors_rgb_u8)` + `snapshot(..., include_colors=True)`),
  `evidencescene.surface.grid_clustering` adds single-pass C11 2D height-grid
  foreground clustering with vertical air-gap decoupling (`cluster_height_grid_2d`),
  `evidencescene.teleop` adds `extract_rim_annulus_points`, and all remaining
  x86_64 SIMD kernels (`voxel_centroids`, `select_existing_points_shadow_fast`)
  use portable runtime AVX-512/AVX2 dispatch backed by thread-local scratch pools.

## Validation

Unit tests cover rotated planes, curved surfaces, exact sample lineage, missing
strips, outliers, discontinuities, allocation bounds, malformed inputs,
multi-view persistent fusion, occlusion retention, anti-ghosting/free-space
carving, duplicates, pose revisions, calibration/frame changes, resets, and
long-session memory bounds. The release scorecards under
`benchmarks/surface_mesh/` additionally validate recorded multi-camera RGB-D
sequences, including persistent vs. per-observation baseline replays and
inspectable PLY mesh artifacts under `benchmarks/surface_mesh/artifacts/`.
Recorded validation is not a claim of long-duration stability or generalization
to all materials and environments.
