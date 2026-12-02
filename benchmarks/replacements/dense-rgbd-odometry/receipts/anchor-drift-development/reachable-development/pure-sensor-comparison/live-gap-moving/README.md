# Transfer of the frozen gap-recovery SDK to moving cameras

The opt-in CUDA worker at commit 7df86a3 was fixed on DexYCB and evaluated without adjustment on all 17 previously opened YCB-M development recordings. The registered roster has 357 object slots, of which 93 were visible. Of those 93, 55 had an omission following an issued primary pose. All 55 ran through the normal registered SDK, along with one gap-free control. For the other visible streams the frozen primary trajectories establish that recovery cannot issue a new pose. All 264 never-visible slots remain in the roster. The driver checks every primary matrix on every replayed stream and independently scores the complete roster. There is no whole-panel timing estimate from this subset of replays.

| Comparison | Recordings | Alignment | Baseline issued / denominator | Prototype issued / denominator | Paired recording-mean AUC gain (cluster bootstrap 95% interval) | Baseline / prototype rotations above 90° |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Pure-sensor SDK | 17 | First visible | 13,136 / 15,350 | 13,141 / 15,350 | +0.00022 [0.00000, 0.00048] | 0 / 0 |
| Pure-sensor SDK | 17 | First common pose | 13,883 / 15,345 | 13,888 / 15,345 | +0.00022 [0.00000, 0.00048] | 0 / 0 |
| Archived pinned native BundleTrack | 10 | First visible | 2,369 / 10,083 | 8,048 / 10,083 | +0.46250 [0.28078, 0.63542] | 2 / 0 |
| Archived pinned native BundleTrack | 10 | First common pose | 8,451 / 9,500 | 8,757 / 9,500 | +0.06127 [0.04255, 0.07888] | 65 / 0 |

The additional poses occurred on a clamp, scissors and a marker in three recordings. All five earned positive ADD credit. Their ADD ranged from 10.4 to 47.4 mm. Four had rotations under 13°, and the marker had 46.5° error. Most of the advantage over native preceded this change. The first-common-pose comparison aligns both workers when both have a pose and an annotated reference. Its change from the first-visible result shows how much initial referencing can affect a comparison.

The separate nine reserved scenes were excluded. [Per-target scores and frame errors](scores.json) · [Roster and trajectory digests](manifest.json) · [56 replayed trajectories](trajectories.tar.gz) · [Reproduction driver](../../../moving-camera/native-development/shared-start-errors/live_gap_moving.py)
