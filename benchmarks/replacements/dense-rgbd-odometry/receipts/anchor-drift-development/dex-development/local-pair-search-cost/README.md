# Surface-pair registration cost on three opened DexYCB streams

The selected streams had the three highest SDK p95 update latencies among grasped tracks in the fifth-cohort matched-T4 run. This diagnostic used an RTX 5090. Full-process replays were serial within each comparison, with separate control, optimized, optimized and control processes. Other local research workloads shared the workstation. An independent serial T4 repeat has been registered. These measurements compare two SDK implementations.

| Stream | Mean control / optimized seconds | Control p95 updates, ms | Optimized p95 updates, ms | Changed pose entries |
|---|---:|---:|---:|---:|
| Scissors, camera 932122061900 | 13.07 / 8.82 | 290, 301 | 179, 186 | 0 |
| Scissors, camera 836212060125 | 5.17 / 5.24 | 101, 100 | 101, 101 | 0 |
| Pitcher base, camera 836212060125 | 3.62 / 3.59 | 87, 87 | 79, 87 | 0 |

Outer-update cProfile samples attributed 5.58 of 13.89 steady registration seconds to 205 calls proposing oriented surface-pair poses on the slowest stream. On the second scissors stream the bidirectional dense residual solver dominated. On the pitcher the slowest decile was dominated by background feature detection. These instrumented observations guided the experiment and were excluded from the timing comparison.

The change from `3d89994` to `e88bf9c` uses point-pair length to bound an exact five-dimensional CUDA neighbor search. It falls back to the original SciPy query for near ties, including the neighbor and distance cutoffs. On 21 real descriptor batches with 79,642 queries, every returned neighbor matched the original. The median of the per-batch median lookup times fell from 5.75 ms to 0.29 ms. This operation-level speedup is separate from the three full-stream results above.

`stream-results.json` records every repetition’s device, timing, memory and raw hash. `raw-trials.tar.gz` holds every output. `sensor-benchmark.json` records descriptor counts, setup cost, timing repetitions and result hashes. The tested harness is preserved here and both SDK source trees are verified by the archive script.
