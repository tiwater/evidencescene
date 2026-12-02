# External pose refinement with a mesh constructed from public depth

The 60 opened transfer tracks retain their primary and previously verified flow outputs. On missing observations this research comparison constructs small colored triangle meshes from earlier masked RGB-D frames that received a primary pose. Each mesh uses range samples from one earlier frame, with triangles spanning a depth discontinuity removed. No labeled mesh or reference pose enters the tracking worker. The mesh is centered on its measured source surface. A frozen FoundationPose refiner starts each earlier view at identity relative rotation and the median current foreground point, and runs three refinement iterations.

The first arm measures what the highest surface-support hypothesis would publish without an independent check. The second requires two earlier primary views, separated by at least three observations, whose metric transformations agree and whose observed ranges and colors explain the current foreground. Neither arm feeds its own estimates back into the mesh. This external development comparison records the source revision and model fingerprint. The SDK remains separately reproducible with its existing dependency set.

[Public-input staging, external worker and scoring](../../../moving-camera/native-development/shared-start-errors/sensor_mesh_refinement.py)
