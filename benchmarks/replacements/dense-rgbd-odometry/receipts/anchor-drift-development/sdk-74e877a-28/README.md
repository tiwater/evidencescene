# Supplementary GPU pose accuracy on 28 open conditions

The expanded-source SDK at 74e877a returned 16,318 poses on 16,380 labeled post-initialization observations, with zero rotation errors above 90°. Pinned native BundleTrack returned 16,176 poses, with one rotation above 90°. The SDK had higher failure-inclusive corresponding-vertex ADD AUC on 24 of 28 conditions. It scored lower on Clock Hard, cracker-box reorientation with reference masks, sugar box with reference masks, and tomato soup can with generated masks. Some mask conditions reuse recordings. [Independent scores](independent-audit.json)

| Laval sequence | SDK AUC | Native AUC | SDK poses | Native poses |
| --- | ---: | ---: | ---: | ---: |
| Cookiejar | 0.88418 | 0.81327 | 295 / 295 | 295 / 295 |
| Clock Full | 0.93373 | 0.91335 | 204 / 204 | 198 / 204 |
| Clock Hard | 0.87215 | 0.89581 | 202 / 202 | 202 / 202 |

The SDK ran locally using the frozen revision. Native scores came from archived trajectories. This comparison measures pose accuracy and coverage using the same observations. Each condition directory contains the raw SDK trajectory, independent scores, and source digests. All 28 native score records matched the earlier audit. The SDK changed 184 matrices on ten conditions relative to its preceding development configuration across 16,408 input frames. [Trajectory hashes and per-condition comparison](verified.json) · [Replay](run.sh)
