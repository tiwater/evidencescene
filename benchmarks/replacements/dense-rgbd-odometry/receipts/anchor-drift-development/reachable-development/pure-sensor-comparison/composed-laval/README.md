# Laval Vicon development comparison

The enrollment comprises Clock Hard, Clock Full and Cookiejar with the registered SAM2 foreground masks. Each stream runs with the composed SDK at 54a50ea, pinned native online pose and pinned native full audit. The source bundle and weights match the isolated SDK replay. The GPU worker receives chronological RGB, mask, depth and camera calibration. The score stage uses the Vicon reference and 100,000 surface samples from the registered object mesh. Missing poses earn zero credit, and the gauge is fixed at frame zero.

For each recording, sorting the SHA-256 of the recording name, a slash and the arm name selects the order. Each arm runs in a fresh process. Stream timing covers observation loading, tracker construction, decoding, inference and delivery of the last pose. It excludes process startup and shutdown. The native worker uses the same source, checkpoint, build and configuration as its DexYCB control. Clock Hard and Clock Full depict the same object, so all three individual comparisons are reported.

[Worker and independent scoring](../../../moving-camera/native-development/shared-start-errors/composed_laval.py) · [Frozen SDK](../composed-worker/)

## Vicon results

| Recording | SDK AUC | Fresh native online AUC | Archived native T4 AUC | SDK poses / labeled | SDK decoded FPS | SDK sampled peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clock Hard | 0.85834 | 0.88002 | 0.89356 | 202 / 202 | 17.58 | 504 MiB |
| Clock Full | 0.92042 | GPU memory exhausted | 0.91314 | 204 / 204 | 17.51 | 514 MiB |
| Cookiejar | 0.88202 | GPU memory exhausted | 0.81113 | 295 / 295 | 17.55 | 514 MiB |

Clock Hard is the one complete fresh pair. Both workers covered all its labeled frames with zero rotations over 90°. Online BundleTrack ran at 7.09 decoded FPS and reached 5,698 MiB of sampled process VRAM. EvidenceScene's AUC was 0.02168 lower. The SDK also had zero severe rotations on the other two recordings.

The three native full-audit runs and two online runs ended with native CUDA allocation errors on the shared RTX 5090. Four failures had 6,068 MiB free at launch. The first run lacked a recorded launch-memory sample. Each failure was recorded separately. Only complete runs contribute an accuracy or speed measurement. The older native T4 trajectories above reached 7,224, 8,388 and 8,828 MiB on Clock Hard, Clock Full and Cookiejar. Their input and mesh hashes were checked and their AUCs independently reproduced against Vicon. They supply historical accuracy context.

[Fresh scores, resource samples and input fingerprints](scores.json) · [Failed native attempts](failures/) · [Archived complete native T4 comparisons](../../../../colab-laval-paired/)

On Clock Hard, median object-center displacement error for consecutive frames was 2.00 mm for the SDK and 1.97 mm for online BundleTrack. At a 50-frame separation the medians reached 11.08 and 7.22 mm. Median relative rotation error rose from 1.63° and 1.56° at one frame to 7.92° and 7.15° at 50 frames. Each interval starts from its own reference pose for this diagnostic. The reported AUC continues to use a single frame-zero alignment. [Fixed-lag motion and mesh-error components](motion-components.json) · [Recomputation](../../../moving-camera/native-development/shared-start-errors/laval_motion_components.py)
