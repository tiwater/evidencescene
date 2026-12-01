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
