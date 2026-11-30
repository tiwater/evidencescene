# Development evidence for sparse RGB-D pose tracking

[The prospective protocol](transfer-protocol.md) records which inputs had been inspected when each implementation was frozen. The [28-condition results](experiments.json) use archived native poses. The [moving-camera experiments](moving-camera/summary.json) compare experimental candidates with the ordinary SDK on the same registered inputs. The [matched T4 comparison](matched-t4/) stores paired native and SDK returns from a dedicated VM. ADD AUC uses a 100 mm cutoff and gives a missing pose zero credit. Scoring excludes the initialization frame and requires an estimate in the first-visible camera gauge. Later raw returns without this reference remain in the receipt.

## Reproducing the development scores

The code base for the experiment patches is Git revision `24f749e`. From a checkout of that revision, decompress the selected `implementation.patch.gz` and pass it to `git apply`. The four sparse-depth and verification follow-ups under `moving-camera` use the same base. Numeric reference poses and object meshes enter the scorer only. For the verified exposure experiment, the scorer below checks the original native trajectory hashes, independently transforms each model point through the first-camera gauge, and compares both arms against the archived results.

```sh
bench=benchmarks/replacements/dense-rgbd-odometry
python "$bench/audit_development_poses.py" \
  "$bench/receipts/anchor-drift-development/exposure-link" \
  "$TICOS_EDGE_ROOT" "$DEX_DEVELOPMENT_MODELS" /tmp/independent-add-scores.json
```

`TICOS_EDGE_ROOT` contains the original development data and native replay receipts. `DEX_DEVELOPMENT_MODELS` contains the publisher's `points.xyz` files for the three multi-object DexYCB tracks. The public suite's ordinary data paths select YCBInEOAT and Laval. For the moving-camera comparisons, prepare the specified group from the original R200 archive, extract each arm's raw trajectory files to separate `control/GROUP` and `candidate/GROUP` directories, then run the scorer.

```sh
python "$bench/ycbm_validation.py" --development-group "$GROUP" prepare "$YCBM_ARCHIVES" "$WORK"
python "$bench/ycbm_validation.py" --development-group "$GROUP" score "$WORK" "$YCBM_ARCHIVES" "$PAIRED_DIR"
```

The raw T4 files bind identical decoded observations, the actual GPU UUID and driver, host boot digest, source and native-library hashes, every per-update latency and the sampled process memory. The earlier T4 runs timed the registered tracker call and stored the first call separately. Cold-start wall time through the first decoded output and decode-to-pose throughput are available only on the follow-up harness. Each visible target runs in its own fresh process; native uses the pinned full-audit output mode and 2 m far plane.

For DexYCB development, use `metric-prior` for the first cohort or `verified-support` for the disjoint actions and camera serials. The publisher archive order fixes the actions for both subjects. The shared prefix cache avoids downloading common archive bytes twice. The tracking worker receives the files under `inputs`, which contain only RGB, depth, target segmentation and calibration. The scorer runs separately with the original labels and mesh points.

```sh
for subject in 20200709-subject-01 20200813-subject-02; do
  python "$bench/cache_dex_development.py" "$subject" "$DEX_ORIGINAL" "$WORK/data" \
    --cohort "$COHORT" --prefix-cache "$SHARED_PREFIXES"
done
python "$bench/pack_dex_development.py" "$WORK" "$DEX_ORIGINAL" --cohort "$COHORT"
python "$bench/score_dex_development.py" "$WORK" "$DEX_ORIGINAL/calibration.tar.gz" \
  "$RETURNED/results" "$SCORE_OUTPUT"
```

The per-recording option `--session` requires both cameras and all registered targets for that recording. The full-cohort command verifies the trajectories of both GPU workers and reproduces the all-object and grasped-object results.
