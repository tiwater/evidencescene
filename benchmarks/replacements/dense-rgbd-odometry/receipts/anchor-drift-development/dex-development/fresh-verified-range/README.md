# Range and bearing recovery on four fresh development actions

The three SDK versions were frozen before accessing these recordings. The fourth version was frozen after the initial three began replaying and before their fresh-action scores were read. All 120 camera-object trajectories used original sensor packets, matched SDK model weights, the same RTX 5090 and host boot. Two scorers checked failure-inclusive ADD independently against the publisher annotations and vertices. These four actions are new recordings of the same two development subjects.

| GPU implementation | Recording-balanced ADD AUC | All poses / labeled frames | Grasped-target ADD AUC | Grasped poses / labeled frames | Rotations above 90° |
|---|---:|---:|---:|---:|---:|
| Frozen SDK | 0.810300 | 1,867 / 2,158 | 0.780742 | 503 / 576 | 0 |
| Bearing recovery | 0.810300 | 1,867 / 2,158 | 0.780742 | 503 / 576 | 0 |
| Verified range | 0.813804 | 1,879 / 2,158 | 0.794757 | 515 / 576 | 0 |
| Range used for registration only (extension) | 0.813804 | 1,879 / 2,158 | 0.794757 | 515 / 576 | 0 |

All 12 additional poses and the AUC gain came from the master chef can in recording 20200813_145532, camera 840412060917. Its trajectory AUC rose from 0.53055 to 0.64267. Across all targets the mean gain was 0.003504 and three of four recording averages were unchanged. The opened drill and scissors recordings are outside this evaluation.

[Original three-arm scores and worker identities](three-arm-scores.json) · [Extension and all per-action scores](extended-scores.json) · [120 raw trajectories](trajectories.tar.gz) · [Observation roster](observation-plan.json) · [Subject 01 source manifest](20200709-subject-01.json) · [Subject 02 source manifest](20200813-subject-02.json) · [Replayer and two-scorer verification](../../depth-intervention/fresh_range_transfer.py) · [Freeze and selection rules](../../transfer-protocol.md)

The bounded two-anchor recovery at `7c1601e` matched the bearing-only AUC and coverage on all 30 tracks, with 1,867 poses and zero severe rotations over 2,158 scored frames. It did not recover the 12 extra can poses produced by filtering in primary registration. [Recomputed scores for five implementations](recovery-scores.json) · [30 additional GPU trajectories](recovery-trajectories.tar.gz)
