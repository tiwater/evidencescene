# v3 vs v2

| Metadata | Baseline | Candidate |
| --- | --- | --- |
| Label | `v2` | `v3` |
| Git SHA | `n/a` | `n/a` |
| Package | `2.8.0` | `3.0.0.dev0` |
| CPU | Intel(R) Xeon(R) CPU @ 2.00GHz | Intel(R) Xeon(R) CPU @ 2.00GHz |

| Workload | Baseline median (ms) | Candidate median (ms) | Δ | Speed-up | Output digest |
| --- | ---: | ---: | ---: | ---: | --- |
| `surface_snapshot_60k_budget_1500` | 0.011 | 0.010 | -0.001 ms | 1.08x | identical |
| `surface_update_60k_points` | 1.130 | 1.088 | -0.042 ms | 1.04x | identical |
| `voxel_centroids_60k_points` | 1.457 | 1.409 | -0.048 ms | 1.03x | identical |
| `rle_box_centroid_480x640` | 0.006 | 0.007 | +0.001 ms | 0.88x | identical |
| `surface_selection_60k_budget_1500` | 0.548 | 0.547 | -0.001 ms | 1.00x | identical |
| `circle_consensus_400_points_256_hypotheses` | 0.162 | 0.158 | -0.004 ms | 1.02x | identical |
| `circular_aperture_fit_400_points` | 0.127 | 0.125 | -0.003 ms | 1.02x | identical |

- Workloads compared: **7**
- Geometric-mean speed-up: **1.01x**
- Output digests: **all identical**
- Scope: synthetic kernel microbenchmark; not recorded-session endpoint latency and not a pose/surface accuracy evaluation
