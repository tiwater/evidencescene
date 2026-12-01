# Frozen GPU tracker on the 28 supplementary development conditions

The independent scorer recomputed corresponding-vertex ADD AUC from retained poses for all 28 conditions. The candidate exceeded archived BundleTrack in 24 conditions. Across the 16,380 scored condition-frames it published 16,318 poses with zero rotation errors above 90°. The archived comparator published 16,176 with one such error. The conditions include repeated recordings under different masks and cannot be treated as 28 independent recordings.

| Laval recording | Candidate ADD AUC | BundleTrack ADD AUC |
|---|---:|---:|
| Clock, hard | 0.8722 | 0.8958 |
| Clock, full | 0.9337 | 0.9133 |
| Cookiejar | 0.8842 | 0.8133 |

The four lower-AUC conditions were cracker-box reorientation with reference masks (−0.0259), Clock hard (−0.0237), tomato soup can with generated masks (−0.0172), and sugar box with reference masks (−0.0037). The GPU candidate ran locally. The comparator trajectories were archived and independently rescored. The matched-GPU independent datasets supply the release comparison. [All per-condition metrics](independent-audit.json)
