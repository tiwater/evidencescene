# EvidenceScene rc3 and BundleTrack on one Colab Tesla T4

The released default tracker, the rc3 oriented-texture option and the tracking-only BundleTrack comparator each replayed all nine YCBInEOAT development recordings using the same reference masks. Each tracker ran once per recording in a new process. Measured workers ran sequentially on one GPU after all inputs were staged. Method order varied across recordings. Completed SDK runs on the same host were retained when the comparator was rebuilt. Each method used one fixed configuration throughout the suite.

| Method | Mean ADD AUC | Poses / scored | Relative mean AUC gain over BundleTrack | Higher AUC | AUC gain >10% | Per-recording p95 speedup over BundleTrack | Highest sampled process GPU memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default SDK | 0.8864 | 7,405 / 7,440 | +3.5% | 8/9 | 1/9 | 1.61–2.93× | 182 |
| Oriented texture | 0.8932 | 7,405 / 7,440 | +4.2% | 7/9 | 1/9 | 1.97–5.17× | 132 |
| BundleTrack | 0.8568 | 7,360 / 7,440 | — | — | — | — | 6,636 |

| Recording | Default AUC | Texture AUC | BundleTrack AUC | Default p95 ms | Texture p95 ms | BundleTrack p95 ms | Paired updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cracker_box_reorient | 0.9173 | 0.9452 | 0.9393 | 155.2 | 105.9 | 329.0 | 374 |
| cracker_box_yalehand0 | 0.8212 | 0.8587 | 0.7826 | 190.9 | 155.5 | 307.0 | 1,298 |
| mustard0 | 0.9299 | 0.9111 | 0.9118 | 127.6 | 84.5 | 324.3 | 736 |
| mustard_easy_00_02 | 0.9229 | 0.9331 | 0.9117 | 131.5 | 79.8 | 317.6 | 688 |
| bleach0 | 0.8389 | 0.7759 | 0.6940 | 108.6 | 61.6 | 318.3 | 662 |
| bleach_hard_00_03_chaitanya | 0.8990 | 0.8736 | 0.8836 | 119.4 | 75.2 | 331.6 | 440 |
| sugar_box1 | 0.9234 | 0.9273 | 0.8811 | 128.4 | 85.6 | 326.3 | 906 |
| sugar_box_yalehand0 | 0.8507 | 0.9140 | 0.8452 | 131.9 | 88.0 | 355.9 | 1,001 |
| tomato_soup_can_yalehand0 | 0.8747 | 0.8996 | 0.8617 | 181.4 | 135.0 | 359.3 | 1,307 |

Both SDK arms used CUDA. The default combined mixed edges with a volumetric anchor. The texture option used signed interior edges across up to four retained views with the anchor disabled. Two recordings informed the texture design. The SDK was frozen before the T4 replay. [Released method and anchor ablation](../oriented-texture-ycb/)

## What the measurements cover

Each cloud worker hashed its decoded RGB, depth, reference masks, timestamps and intrinsics. Only the offline scorer used the annotated poses and object mesh. The scorer verified the previously registered observation and mesh hashes, frame identity, trajectory checksums and common host boot digest. ADD AUC uses corresponding mesh vertices, frame-zero alignment and a 100 mm cutoff. Every missing post-initial pose contributes zero. Each recording has equal weight in the suite mean.

The p95 columns use the same 7,412 post-initial updates across the three methods. The timer spans the registered tracking call. It excludes image decoding, mask generation and initialization. BundleTrack's driver skips an update when its eroded input mask is empty. Those indices are excluded from every latency column and retained in every accuracy denominator. Each per-recording speedup divides BundleTrack's p95 by the SDK's p95. GPU memory is the highest per-process value sampled by nvidia-smi during each run. The resource records also include device memory in use immediately before each measured worker. Physical manipulation latency and task success require separate measurements.

## Comparator and provenance

The SDK uses v3.2.0rc3 (commit `8e1927f6`). The comparator uses the BundleSDF repository's BundleTrack implementation at `ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1`, the verified outdoor LoFTR checkpoint, the v2.8.0 pinned tracking adapter and the registered suite driver. It uses tracking-only `full_audit`, four BA frames, 320-pixel features and the registered contiguous retirement policy.

The RANSAC stable-winner, dense-pair count and inverse-intrinsics source files match the SHA-256 values from the registered native build lineage. Preliminary runs before restoring these three controls are excluded. The comparator was rebuilt for CPython 3.13, CUDA 13 and SM 75. The rebuild used PCL 1.14 pointer and distance APIs and omitted unused OpenCV CUDA includes. Unavailable SIFT descriptor-matching entry points throw on invocation. The measured route uses LoFTR. Its Python inference and reference-feature caching patches follow the registered comparison. The dependency manifest records the checkpoint and native library hashes. BundleTrack's fresh sequence mean was 0.8568. Its previous T4 mean was 0.8499 on the same observations. The earlier comparison used different native binaries and Python dependencies. [Earlier T4 receipts](../../replacements/dense-rgbd-odometry/receipts/colab-ycb-suite/)

[Scores and hashes](scores.json) · [Compiler, runtime and source provenance](environment.json) · [All timestamped poses, timings, resource records and native binary manifest](trajectories.zip)

## Replay and rescore

Use `benchmarks/replacements/dense-rgbd-odometry/paired_resources.py` with arm `edge-cuda` for the default, `edge-cuda --oriented-texture` for texture and `bundletrack` for the prepared comparator. Each invocation takes the recording name, a distinct output directory and `--masks reference`. The historical adapter and native binaries are external to the released SDK.

To independently score one pair, unpack the archive and copy the two `edge-cuda-*.json` files for one SDK mode and the two `bundletrack-*.json` files for the same recording into a fresh directory. With `EVIDENCESCENE_YCB_ROOT` pointing to the registered local recordings and meshes, run the existing scorer.

```sh
python benchmarks/replacements/dense-rgbd-odometry/rescore_cloud.py pair results --arms edge-cuda bundletrack
```
