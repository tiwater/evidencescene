# A first scene with EvidenceScene v4

Did the block move, and what did the camera see? Submit two calibrated RGB-D observations. Your agent can read the estimated displacement in world coordinates, and an operator can inspect the measured points from the same scene revision.

## Run it

From a v4 checkout with Python 3.10 or newer, run the [two-frame example](../examples/v4_scene_changes.py).

```sh
python -m pip install -e .
python examples/v4_scene_changes.py /tmp/block.ply
```

The example generates a block on a table under one fixed overhead camera. It moves the block eight pixels between captures and supplies only the color image, metric depth and calibration. Expect `obj_0 translated` with a displacement of about **+0.030 m along world X**, followed by the observing camera ID. Open `/tmp/block.ply` in a point-cloud viewer to inspect the second observation. Its header records the scene ID, epoch and revision.

## Connect your camera

For each synchronized acquisition, supply one `RGBDFrameInput` per camera. Use aligned color (`H × W × 3`, RGB uint8) and optical-axis depth (`H × W`, float meters), the intrinsics for that image, and the camera-to-world transform at capture time. The camera axes are X right, Y down and Z forward. Use the same world frame across acquisitions and supply the capture timestamp in nanoseconds on the named clock.

```python
from evidencescene.spatial_runtime import EvidenceSceneRuntime, RGBDFrameInput

scene = EvidenceSceneRuntime(frame_id="world")

def observe(rgb, depth_m, K, world_from_camera, capture_ns):
    frame = RGBDFrameInput(camera_id="overhead", rgb_u8=rgb, depth_m=depth_m,
                           intrinsics_3x3=K, world_from_camera_4x4=world_from_camera)
    return scene.ingest_frames([frame], clock_id="camera", observation_ns=capture_ns)
```

Save the results of two calls to `observe` as `before` and `after`. Each result already contains the entity states and relations for that revision. Entity IDs also work for objects without names.

```python
for entity_id, state in after["entity_states_3d"].items():
    print(entity_id, state["visibility"], state["supported_by"], state["contained_in"])

delta = scene.compute_scene_delta(before["cursor"], after["cursor"])
for entity_id, change in delta.entity_deltas.items():
    print(entity_id, change.delta_class, change.translation_xyz_m, change.reason)

cloud = scene.surfels_payload()
if cloud["cursor"] == after["cursor"]:
    points_for_viewer = cloud["surfels"]  # world XYZ (m), RGB (0–1), camera count
```

`surfels_payload()` reads the current point cloud. If another producer has advanced the scene, pair that cloud with the matching state before displaying overlays. A separate agent reader can use `get_entity_states(expected_cursor=cloud["cursor"])`. On `RevisionConflict`, fetch the current cloud and retry the paired read.

## What the agent can conclude

| Result | Interpretation |
| --- | --- |
| `translated` | ES associated the two observations and measured a displacement. Inspect the vector in meters. |
| `placed_in` | A containment relation was added. Inspect `containment_added` for the container and `support_added` for any newly detected support. |
| `occluded_unknown` | ES lacks evidence to establish the change. Read `after_visibility` and `reason`. A later observation from another angle may resolve it. |
| `disappeared_observed_free` | Depth rays measured the former location as free. The new location of the object is still an open question. |

For long sequences, save the changes that matter while both revisions are retained. The diff compares the two endpoints. A reset or an evicted snapshot can raise `RevisionConflict`. Mask-free entity IDs are strictly monotonic per scene epoch, so after the table clears, a newly appearing object receives a fresh ID rather than reusing an old disappeared ID.

The [containment and occlusion examples](../tests/test_v4_m2_volumetric_entity_graph.py) exercise richer scenes. The placement sequence supplies per-object masks and stable IDs. For millimeter-scale questions, see the [feature measurement and mating examples](../tests/test_v4_m3_clearance_and_precision.py), which specify a local search region and geometric tolerances.
