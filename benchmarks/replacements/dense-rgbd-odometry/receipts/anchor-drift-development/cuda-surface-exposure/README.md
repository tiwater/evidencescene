# Surface exposure correction on the GPU

During dense RGB-D registration the GPU samples the surface residuals for up to 12 perturbed poses in a batch. Each pose needs three medians computed only on measured fitting cells with compatible projected color-contour and depth residuals. SDK `e88bf9c` transfers the residuals to the CPU before computing these offsets. Experimental SDK `57bc2a3` computes the medians on the GPU before the same transfer. Validation pixels use exposure offsets determined from fitting pixels. Both implementations leave the exposure unchanged below 12 supporting samples.

The CUDA parity test compared every bit of every output channel to the NumPy reference across 12-pose batches with 11–900 samples, even and odd support counts, tied colors, masked cells and boundary values. A second check used 40 timed repetitions per implementation at each of six synthetic sizes, each starting with residuals already resident on the GPU. All outputs matched. The timing includes the transfer back to the host and excludes generation of the synthetic input. These are measurements on a shared RTX 5090 running other GPU work.

| Surface samples | Proposed poses | Existing median and transfer, µs p50 | Experimental median and transfer, µs p50 |
|---:|---:|---:|---:|
| 50 | 1 | 39.6 | 53.6 |
| 50 | 12 | 191.4 | 1949.5 |
| 300 | 1 | 44.3 | 35.0 |
| 300 | 12 | 324.5 | 408.7 |
| 900 | 1 | 71.2 | 638.7 |
| 900 | 12 | 540.9 | 2311.8 |

Moving the median onto the GPU increased median latency in five of the six shared-device conditions. These data support retaining the existing implementation pending matched full-stream trials. The registered publication worker continues using the existing path. [Individual timings](offsets.json) · [Reproduction](bench_offsets.py)

A second implementation, `f18959f`, keeps GPU surface sampling and batches the CPU correction across the 12 perturbations after transfer. It preserves the original single-pose calculation. On the same six synthetic sizes its results were bit-identical to the original. In this run, p50 for 12 poses fell from 189.7 to 56.8 µs at 50 samples, from 339.6 to 153.7 µs at 300 samples, and from 560.4 to 341.3 µs at 900 samples. The single-pose measurements differed by less than 2 µs. These times cover one operation, including the transfer. [Individual batched timings](batched-offsets.json)

The full-stream comparison uses four opened DexYCB streams and two opened YCB-M streams from the previous exact-motion voting study. Each stream runs in the order frozen control, CUDA correction, batched CPU correction, batched CPU correction, CUDA correction, frozen control. Both comparisons reuse the same control pair. The verifier checks all pose bits, abstentions, decoded observations, runtime weights and source fingerprints against the registered SDK revisions before producing timing summaries.

The two counterbalanced repetitions completed on the shared RTX 5090. Both alternatives reproduced every pose matrix and abstention on all six streams. The table gives end-to-end stream time in seconds, averaged over the two repetitions per implementation. Per-frame percentiles, first-output times and process memory measurements are in the linked reports.

| Development stream | Frozen GPU tracker | GPU median | Batched host median |
|---|---:|---:|---:|
| Scissors, camera ending 1900 | 24.79 | 24.80 | 25.39 |
| Scissors, camera ending 0125 | 15.96 | 15.10 | 13.54 |
| Pitcher | 7.41 | 7.61 | 7.47 |
| Drill | 10.41 | 10.56 | 10.69 |
| Moving camera, marker | 19.18 | 19.14 | 22.27 |
| Moving camera, sugar box | 22.25 | 23.48 | 22.52 |
| Sum | 100.00 | 100.69 | 101.88 |

The faster batched microbenchmark did not yield a full-stream improvement across this roster. Both alternatives remain experiments. These paired timings compare SDK implementations on a shared device. The formal comparison with native BundleTrack uses separate matched-hardware trials. [GPU median results](gpu-streams.json) · [Paired GPU-median trajectories and timings](gpu-raw-trials.tar.gz) · [Batched host results](batched-streams.json) · [Paired host-median trajectories and timings](batched-raw-trials.tar.gz)
