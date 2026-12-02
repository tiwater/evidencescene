# Sensor evidence during short and long tracking gaps

Each experiment uses the archived SDK `00e6fd9` as its causal history. It may read public RGB, sensor depth, intrinsics, target masks and earlier published SDK poses. It cannot read native poses, object meshes or dataset object/hand poses. The independent scorer uses the original annotations after prediction. Newly estimated poses never become future anchors. The five opened cohorts total 170 registered tracks. All variants were evaluated on the same original input and SDK hashes. Release holdouts are separate.

| Recovery method | Annotated poses added | Development cohorts with additions | Added rotations over 90° | Added centroid errors over 100 mm |
|---|---:|---:|---:|---:|
| TinyRoMa on RGB, best validated link | 13 | 1 | 0 | 0 |
| TinyRoMa on RGB, two agreeing earlier views | 2 | 1 | 0 | 0 |
| TinyRoMa on silhouette, luminance and sensor relief, either rule | 0 | 0 | 0 | 0 |
| Sensor surface and camera background, absolute match | 18 | 3 | 0 | 0 |
| Sensor surface and camera background, absolute match and rival-motion rejection | 17 | 3 | 0 | 0 |

The RGB matcher’s additions all occurred on the previously inspected scissors track. Matching an earlier crop against itself sometimes produced zero accepted reciprocal points on small low-texture targets. Encoding the mask and measured range in the image did not improve the result. The learned matcher is an experimental diagnostic.

The rival-checked surface method recovered 12 clamp poses, two scissors poses and three other poses. The clamp additions had 62–69 mm centroid error and 47–52° rotation error. Local surface evidence can verify that an object moved little relative to a prior observation while inheriting the absolute error of that prior pose. The integrated candidate at `3d89994` adds a spatially distributed background contrast test, excludes pending metric links and runs after the full recent-view tracker. Its results must be checked independently.

## Reproduction

Use the original development dataset and matching `local-dex-planar-grasp*` receipt. Use the CUDA environment with PyTorch 2.8.0, RoMa 0.1.2, CuPy 14.2.0, model hashes checked by each extractor, and the source hashes in `learned-source-sha256.json`. Set `PYTHONPATH` to the SDK at `ca8bf81`, the benchmark directory and its `receipts/anchor-drift-development/verified-planar-grasp` subdirectory. Keep BLAS and OpenMP on one CPU thread. The GPU computes both forward and reverse dense warps or evaluates the competing measured surface transformations.

For each matcher call `learn.py DATA SDK_RECEIPT MATCHES TORCH_HUB_DIRECTORY` from the corresponding method folder, then `fit.py DATA SDK_RECEIPT MATCHES FITS`. The latter separates fitting and validation sensor cells. For the visibility ablation use `visible-surface/run.py DATA SDK_RECEIPT FITS`. For either study, `score.py DATA SDK_RECEIPT NATIVE_RECEIPT FITS SCORES` verifies the original actions, models and SDK trajectories and reproduces the earlier SDK score before evaluating additions. Labels and native scores enter only at this last step. The archived correspondences and fits can be used directly to rerun the subsequent stages. Summary and per-frame score files preserve both successful and empty results.

## Integrated SDK on the opened recordings

The full GPU SDK at `3d89994` returned 18 additional annotated poses relative to `ca8bf81`, with zero earlier poses revised or removed. The additions came from three cohorts (14 sparse-origin, three grasp-silhouette and one integrated-recovery). None exceeded 100 mm centroid error or 90° rotation error. Of the 14 sparse-origin additions, the median rotation error was 51.2°. The accuracy of the externally accepted anchor remains important to the recovered absolute pose.

Across 170 tracks and 20 distinct opened DexYCB recordings, the SDK returned 11,440 of 12,158 labeled poses versus pinned native’s 11,376. The recording-balanced ADD AUC gain was +0.02165, with a two-subject bootstrap interval [+0.00393,+0.03936]. There were zero versus 130 severe rotations. Grasped-object coverage still lagged (2,763 versus 2,787). The comparisons use local RTX 5090 SDK trajectories and archived T4 native trajectories on identical decoded observations. They support development accuracy analysis. The five `local-dex-surface-3d89994*` receipts and `surface-3d89994-open-aggregate.json` accompany the raw evidence in the sibling `dex-development` directory.

The source audit verified both worker identities for all 170 tracks. A cache-name collision with an archived older experiment was caught during packaging of the 38-track cohort. Its original raw trajectories and historical source hashes were preserved and checked. The current run uses revision-specific paths. Its 38-track cohort was inferred again in a clean directory, and every stored trajectory was verified against its frozen worker’s source hashes before aggregation.
