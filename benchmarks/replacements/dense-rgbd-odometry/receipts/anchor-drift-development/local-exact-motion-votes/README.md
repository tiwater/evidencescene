# Exact motion voting on opened development streams

The frozen CUDA SDK sorts quantized seven-coordinate tuples to combine votes for similar 3-D motions. The experimental SDK encodes each tuple as an ordered integer when the full range fits, preserving the first representative and vote count in every cell. It retains the original tuple sort for wider ranges. The same integer ordering selects the first depth reading in a 3-by-3 image cell. The resolution of the grid, the pose solver, and the confidence thresholds are identical.

These trials compare the frozen SDK with the experimental SDK on one RTX 5090 and one host boot. The three previously diagnosed slow DexYCB streams exercise different bottlenecks. The power drill exercises abstention during grasp. Two objects from a previously opened YCB-M recording exercise moving-camera registration. Two fresh processes per implementation ran in frozen, experimental, experimental, frozen order for each stream.

| Development stream | Frames | Published | Frozen SDK seconds, two runs | Experimental SDK seconds, two runs | Reduction in mean elapsed time |
|---|---:|---:|---:|---:|---:|
| DexYCB scissors, camera 932122061900 | 72 | 72 | 8.46, 8.44 | 7.80, 7.85 | 7.4% |
| DexYCB scissors, camera 836212060125 | 72 | 39 | 5.02, 5.02 | 4.95, 5.01 | 0.8% |
| DexYCB pitcher base | 74 | 74 | 3.54, 3.55 | 3.14, 3.21 | 10.5% |
| DexYCB power drill | 72 | 55 | 4.60, 4.61 | 4.47, 4.51 | 2.6% |
| YCB-M large marker | 172 | 149 | 8.63, 8.84 | 8.81, 8.85 | −1.1% |
| YCB-M sugar box | 172 | 172 | 8.41, 8.23 | 8.15, 8.39 | 0.6% |

The two SDKs returned the same 561 poses, bit for bit, and the same 73 abstentions across 634 distinct frame positions. Two repetitions characterize these selected workloads. The moving-camera changes were small relative to the spread of individual runs. This SDK experiment ran on a shared workstation. The registered BundleTrack comparison continues with the original frozen worker on Colab T4s. [Trial identities, cold and steady timing, memory and output digests](stream-results.json) · [Raw trajectories](raw-trials.tar.gz)

Run `python summarize.py` in this directory to verify the raw archive against the two Git revisions and regenerate the JSON table. For replay, check out each revision listed in the summary and configure the same CUDA runtime, Depth Anything metric model, RAFT weights, and hand landmarker used for GPU development. Use the revision's `benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py PACKET sdk-cuda TARGET OUTPUT` for the four identified DexYCB camera packets. For YCB-M, run `ycbm_validation.py --development-group 004_007_024_037_040_052 run INPUTS OUTPUT --backend sdk-cuda --scene 004_007_024_037_040_052 --target TARGET --measure-resources`. The archived development runners record the metric model hash. The publication runner additionally records the RAFT and hand model hashes. [Verification script](summarize.py)

### Accuracy on the two development environments

We rescored the earlier frozen SDK on the three opened streams common to the T4 and 5090 archives. The tracking module sources and decoded inputs matched. The harness, GPU, driver and some package versions differed across environments. The T4 native and SDK runs used the same physical device and boot. Two separate implementations of frame-zero-aligned, failure-inclusive ADD AUC agreed to 1e-10. The archived native scores were independently reproduced.

| Stream | Frozen SDK, RTX 5090 | Frozen SDK, T4 | Native BundleTrack, same T4 |
|---|---:|---:|---:|
| Pitcher base | 0.94689 | 0.94689 | 0.94787 |
| Scissors, camera 836212060125 | 0.34051 | 0.36031 | 0.69385 |
| Scissors, camera 932122061900 | 0.87500 | 0.88976 | 0.57885 |

On the weaker scissors view, native published on 31 post-initial frames where the T4 SDK abstained. Every one of those 31 poses had ADD below 100 mm. Median ADD was 36.3 mm, and three had rotation error above 90°. All 31 frames had sensor depth in the supplied target mask, with 128–1,934 valid pixels and a median of 483. This establishes a recovery failure worth investigating across development recordings with partial object support. The other view of the same object shows why a single viewpoint can misrepresent either tracker's performance. [Per-frame data and digests](environment-scores.json) · [Independent recalculation](compare_environments.py)
