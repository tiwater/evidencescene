# Clean SDK against archived native BundleTrack on ten moving-camera development recordings

We paired GPU SDK fe78c52 with the pinned native BundleTrack outputs for every registered slot of the ten opened YCB-M recordings with complete native archives. We independently decoded their observations, checked both trajectory hashes, the frozen native binary/configuration and SDK source manifests, and rescored both against the original annotated transforms and mesh vertices. Recomputed first-visible scores matched each arm's original accuracy records. The SDK ran on a local RTX 5090 and native ran previously on a Colab T4. This comparison addresses accuracy. Timing and memory for the publication comparison use a separate, same-GPU protocol.

| Alignment | Tracks scored | Labeled frames | Scorable poses, SDK / native | Severe rotations, SDK / native | Recording-weighted ADD AUC gain (95% recording bootstrap) |
|---|---:|---:|---:|---:|---:|
| First visible frame | 61 | 10,083 | 8,713 / 2,369 | 0 / 2 | +0.52056 [0.36481, 0.66518] |
| First annotated frame with poses from both workers | 59 | 9,666 | 8,841 / 8,597 | 0 / 65 | +0.06585 [0.04377, 0.08496] |

The roster covered 210 slots. A missing first pose can prevent a whole track from being scored in its first-visible coordinate frame even when the worker later emits poses. The shared-start comparison describes relative tracking after both methods initialize. It excludes two visible tracks with no common annotated starting pose and omits the frames up to the common anchor on the other tracks. Both alignments are development evidence.

Native scored higher on 9 of the 59 tracks in the shared-start comparison. The largest gap was on the tomato soup can in 005_007_010_019_051. The SDK had 91 scorable poses to native's 153, with a 0.18125 AUC deficit. The mug in 004_007_024_037_040_052 had higher SDK coverage (158 versus 154) and lower accuracy (−0.06619 AUC). Those losses point to different failure modes. [Full per-target scores and anchors](scores.json) · [Reproduction script](score.py) · [Native raw trajectory archives](../../matched-t4/integrated-all-open/) · [Clean SDK raw trajectories](../first-metric-link/bearing-only-parent/)
