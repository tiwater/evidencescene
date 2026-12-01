# Comparison of the two tracker branches on shared development observations

The five original opened DexYCB cohorts include 170 object tracks in 20 recordings from two subjects. Both branches used identical decoded RGB, native depth, masks, and camera geometry. We verified every trajectory checksum, all tracker-module hashes, and both branches' original scores, then independently scored the matrices under a common frame-zero convention. Rotations are projected to SO(3) before scoring. [Paired data and both worker identities](scores.json) · [Reproduction](../../moving-camera/native-development/shared-start-errors/compare_opened_workers.py)

| Tracker | Recording-weighted ADD AUC gain over native | Published / labeled | Published rotations above 90° |
| --- | ---: | ---: | ---: |
| Native BundleTrack | Reference | 11,376 / 12,158 | 130 |
| Pure-sensor SDK | +0.03051 | 11,523 / 12,158 | 1 |
| Expanded-source SDK | +0.02391 | 11,469 / 12,158 | 0 |

Pure-sensor led expanded-source by 0.00660 AUC (two-subject bootstrap interval +0.00394 to +0.00925). On the grasped subset expanded-source led by 0.00542 (−0.00379 to +0.01463). The five-cohort experiment predates the pure-sensor release commit. Its recorded checkout label is 1e4a4c9, but every tracking module, the registered-input class and the backend factory match the worker frozen at fb3fe81. The development replay harness differs from the cloud harness, and NumPy was 2.5.5 locally versus 2.5.4 in the L4 lock. Recomputing the earlier unprojected scores reproduced them, with at most 0.000060 track AUC difference after common rotation projection. This comparison supports development accuracy and coverage conclusions. Its warm development runner does not provide a same-device end-to-end performance comparison.
