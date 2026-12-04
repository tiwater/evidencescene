# v3.2.0rc2 shared state and tracking measurements

## One scene, two consumers

On a Ryzen 9 9950X, one SDK runtime published a decoded two-camera SO-101 simulator capture, served the tabletop view, committed an indexed selection, assessed it and revalidated it. Both builds used the native extension, one BLAS thread, the same capture, an advancing simulation clock and a different vertex on each iteration. The order alternated over four warm-up and 100 measured pairs. Each pair matched the tabletop vertices, triangle indices, colors, full colored surfels with support, cylinder record and selected target. File decode, network, display and robot motion are outside this timer. [Per-stage samples](handoff.json)

| Decoded input through revalidation | p50 | p95 |
| --- | ---: | ---: |
| SDK at 2225aa8a | 45.08 ms | 56.76 ms |
| v3.2.0rc2 | 19.70 ms | 27.40 ms |

From a source checkout with the SDK installed, run the following commands.

```sh
git show 2225aa8a:evidencescene/spatial_runtime.py > /tmp/es-spatial-baseline.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/planning/bench_shared_handoff.py /tmp/es-spatial-baseline.py
```

A separate test ran the SO-101 simulator host, spatial service and SIRA console over loopback HTTP. A Chromium browser using SwiftShader clicked a visible mesh in a fixed simulated workcell. The planner evaluated the exact selection revision and revalidated it. After two warm-up clicks, all 20 tabletop points returned a target and all 20 off-axis cylinder points returned a hold. Sending the previous displayed cursor after each commit produced 40 HTTP 409 responses and preserved each current selection. The click-through-revalidation median was 59.98 ms and p95 was 61.75 ms. The interval includes scripted browser input, hit testing, HTTP selection, assessment and revalidation. Physical actuation, acquisition, operator reaction and wide-area network latency are outside the interval. This measures two repeated cases. [Click records](browser-handoff.json)

With the matching local SIRA integration, run `MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/spatial_viewer_handoff.py` from its checkout. The benchmark uses Playwright Chromium and accepts an alternative executable via `--chromium`.

## Real-video tracker comparison

We used the two complete YCBInEOAT development recordings available for the rc1 tracking check. Each implementation ran twice in separate processes on one RTX 4090 D. All runs used registered RGB-D, reference masks, identical camera intrinsics and scoring meshes. Frame 0 fixes the pose gauge. Post-initial missing poses contribute zero to corresponding-vertex ADD AUC over 0–100 mm. Each p95 measures all post-initial update calls, including unsuccessful calls. Open3D timings include conversion and upload of the masked frame; returning the transformation to the CPU synchronizes the result. [Per-run scores and hashes](tracking.json) · [Eight trajectories](trajectories.zip)

| Recording | Method | ADD AUC across two runs | Published / scored | Update p95 |
| --- | --- | ---: | ---: | ---: |
| Cracker box | EvidenceScene | 0.9173 | 374 / 374 | 29.5–31.1 ms |
| Cracker box | Open3D hybrid odometry | 0.4965–0.4969 | 364 / 374 | 13.5–14.0 ms |
| Sugar box | EvidenceScene | 0.8507 | 1,001 / 1,001 | 26.4–26.5 ms |
| Sugar box | Open3D hybrid odometry | 0.0412–0.0529 | 75–76 / 1,001 | 12.7–12.9 ms |

Open3D 0.20.0 used its CUDA tensor multi-scale hybrid odometry defaults on foreground depth, with source-to-target poses accumulated from frame 0. On a singular system or unusable estimate it scored a miss and retained its last successful reference. Long gaps can therefore dominate its AUC. It is a frame-registration baseline. The archived object tracker BundleTrack scored **0.9384** on cracker box and **0.8462** on sugar box on the same sequences. Its archived timing was recorded on a different GPU. The earlier nine-recording same-T4 comparison has its own protocol. [Open3D method](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_odometry.html) · [Paired T4 measurements](https://tiwater.github.io/evidencescene/benchmark/#same-host)

Use the existing qualification harness with the same YCB root, scoring models and archived BundleTrack result files as the rc1 check. Install Open3D in the benchmark environment. Substitute the sequence name and distinct output directories for each repeat.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/replacements/dense-rgbd-odometry/qualify.py cracker_box_reorient reference /tmp/es-cracker --sdk --edges --device cuda --volume-gate off
python benchmarks/replacements/dense-rgbd-odometry/qualify.py cracker_box_reorient reference /tmp/o3d-cracker --open3d --device cuda
```
