# Frozen GPU tracker on the sixth opened DexYCB cohort

The 32 camera-object tracks cover four development actions from two subjects. The frozen publication SDK ran on the RTX 5090 using the sealed cloud package. The original T4 trajectories for BundleTrack and the previously tested SDK were verified against their recorded checksums, worker identities and decoded observations. Independent scoring reproduced both archived arms using the original annotations and meshes. Use this replay for accuracy. The original matched-T4 study provides the timing measurements for its own two implementations. [Original study](../matched-t4-planar-grasp-transfer/README.md)

| Population | Recording-balanced ADD-AUC gain | 95% subject-cluster interval | EvidenceScene coverage | BundleTrack coverage |
|---|---:|---:|---:|---:|
| Sixth cohort, all tracks | 0.00561 | 0.00168–0.00955 | 2,202 / 2,292 | 2,208 / 2,292 |
| Sixth cohort, grasped objects | 0.01033 | 0.00387–0.01678 | 555 / 572 | 561 / 572 |
| Six opened cohorts, all tracks | 0.01897 | 0.00356–0.03439 | 13,642 / 14,450 | 13,584 / 14,450 |
| Six opened cohorts, grasped objects | 0.02251 | 0.00940–0.03563 | 3,318 / 3,436 | 3,348 / 3,436 |

The sixth cohort missed the one-point all-track gain and coverage gates. Across all six cohorts the frozen SDK had zero published rotations above 90° and native had 130. These 202 tracks represent 24 recordings but only two independent subjects. [Sixth-cohort scores](archived-native-accuracy.json) · [Six-cohort scores](../pairs-e88bf9c-six-cohort-aggregate.json)

The power-drill stream in camera 932122062010 had the most single-backend frames. All 17 native-only poses on the cohort occurred here. Their median centroid error was 132 mm and every one exceeded 100 mm. EvidenceScene also published two poses with centroid error above 100 mm before it stopped returning poses. Across the cohort, the SDK alone published another 11 poses, which contributed 0.00346 to its recording-balanced gain. This distinguishes a meaningful coverage gap from an accurate return that could have replaced an abstention. [Per-track physical errors](coverage.json)

The [diagnostic figure](grasp-publication.pdf) shows three actual RGB frames, the supplied mask boundary in white and the projected model centroids. Frame 0 establishes the common gauge. The line chart shows corresponding-vertex ADD in millimetres. The two strips mark every post-initial published pose, including poses above the scoring limit. The middle image is the midpoint of the native-only frames and the last image is the end of the recording. [Figure source](plot_gap.py)

The input cohort is `dex-planar-grasp-transfer` in the local benchmark cache. The complete SDK trajectories are in [candidate-tracks.tar.gz](candidate-tracks.tar.gz). The original native streams and prior SDK trajectories are in the sibling matched-T4 receipt. Run `coverage.py` with the prepared cohort and that receipt to regenerate the decomposition. Run `plot_gap.py` with the same two arguments and an output PDF path to regenerate the figure.

The [GPU pose evidence notebook](../../../../../../colab/gpu_pose_evidence.ipynb) verifies all six cohorts against the archived trajectories and reconstructs the T4 measurements from all 15 trial receipts. Build its 9 MB input with [pack_gpu_pose_evidence.py](../../../../../../colab/pack_gpu_pose_evidence.py). The notebook runs on a CPU runtime. Original GPU inference times come from the retained worker receipts.
