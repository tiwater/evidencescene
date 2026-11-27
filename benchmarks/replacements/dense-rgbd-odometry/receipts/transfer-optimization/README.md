# Bounded transfers and masked corner detection

The control is 59c9483. The candidate uses the same observation model, thresholds and calibration. It downloads only the depth and support rows that the mask morphology can modify, uploads only the appearance region needed by the blur and gradient operators, and limits corner detection to full-width rows around the mask. These bounds come from the operator footprints and the current sensor observation. Preserving the full row width retained OpenCV's corner ordering on repeated textures. A tighter rectangular corner crop matched all 142 sampled Laval frames and was faster there, yet changed corner selection in 25 of 300 synthetic inputs. We discarded it and kept full row width. The full-width implementation matched all 300 synthetic inputs.

The 28 previously inspected conditions serve as development regression cases. The trajectory check uses the existing CUDA archives for the same inputs. It compares each decompressed pose list byte for byte, including initialization and missing poses, then checks the original AUC, denominator, number of returned poses and severe-error count. This replay did not open the reserved YCB-M scenes or run a new BundleTrack trial.

Reproduce the comparison from the repository root with the directory containing the new score and pose files in the second argument.

```sh
d=benchmarks/replacements/dense-rgbd-odometry
python "$d/verify_optimization_replay.py" "$d/receipts" /path/to/replay report.json
```

Each entry in `paired-timings.json` compares complete registered SDK updates in four fresh processes per recording, ordered control, candidate, candidate, control on a shared Ryzen 7 9800X3D / RTX 5090 workstation. CPU timing used one pinned core. Each process used one OpenCV thread. The two recordings cover 1920×1080 (Clock-hard) and 640×480 (bleach0, reference masks). Each summary is the median of the two corresponding run quantiles. These repeats describe run-to-run variability on this host.

`depth-timings.json` isolates the cost of the depth-conditioning call on 40 sample pairs per resolution. `transfer-bytes.json` counts array elements times item size from each mask's geometry. The figures give median depth/support download bytes per frame and appearance upload bytes for one full-view refinement. They exclude other transfers and GPU work. On Clock-hard the median depth/support download falls from 18,662,400 to 3,801,600 bytes. A full-view appearance upload falls from 8,294,400 to 126,464 bytes.

The intermediate depth-only CUDA change gave mixed end-to-end timings. Adding bounded appearance uploads improved Clock-hard timings but slowed bleach0. Both intermediate timing series are retained. The depth-plus-appearance replay independently reproduced all 16,408 archived rows across 28 conditions before the corner change was evaluated.

| Device and recording | Control p50 (ms) | Candidate p50 (ms) | Control p95 (ms) | Candidate p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| CUDA · Clock-hard | 38.13 | 27.65 | 49.58 | 38.99 |
| CUDA · bleach0 | 7.98 | 6.52 | 17.26 | 17.01 |
| CPU · Clock-hard | 54.64 | 48.52 | 74.87 | 72.91 |
| CPU · bleach0 | 12.81 | 11.58 | 21.31 | 20.44 |

The CPU comparison exercises the masked-corner change alone. Moving the scan to supported rows preserves the original image width and requires a four-pixel halo. On every fifth frame of the three Laval development recordings, the original and bounded calls returned identical ordered corners on all 142 samples. The median corner detection times were 6.08 to 1.35 ms on Clock-hard, 5.95 to 1.36 ms on Clock-full and 5.95 to 1.04 ms on Cookiejar. These are component times.

The final candidate at 693dcc2 reproduced the archived pose bytes, scores and availability on all 16,408 frame records across 28 development conditions. The previously reported five AUC deficits against BundleTrack remain. [Per-condition trajectory hashes and input identities](final-trajectories.json)
