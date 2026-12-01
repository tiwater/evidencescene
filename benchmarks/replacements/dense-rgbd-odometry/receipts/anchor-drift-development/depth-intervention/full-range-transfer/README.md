# Interaction between range rejection and pose selection

All six opened DexYCB cohorts comprise 202 target streams, 24 recordings, two subjects, and 14,450 scored post-initial frames. Both range experiments ran through the registered GPU SDK. The replayer checked source, observations, GPU identity and host boot against the original development trajectories. Two scorers independently evaluated the saved trajectories. Timing from these shared-device accuracy runs is excluded.

| SDK | Published / 14,450 | Rotations above 90° | Change in recording-balanced AUC vs frozen SDK |
|---|---:|---:|---:|
| Frozen SDK, e88bf9c | 13,642 | 0 | — |
| Range filtered throughout, 1c2d339 | 13,666 | 23 | +0.000007 |
| Range filtered in registration, d5bfc50 | 13,660 | 23 | +0.000003 |

All 23 severe errors occurred on the foam brick in recording 20200813_155922, camera 836212060125, frames 49–71. Angles reached 122.95°. The development score of the registration-only filter fell from 0.88229 to 0.74368 on this stream. The filter rejected 359 readings on frame 38, the first frame on which the trajectory diverged. From frame 40 the frozen SDK obtained the pose through occluded-shape recovery. On the same frames the filtered registration returned a pose, taking precedence over that recovery. Preserving the raw observation for later checks therefore did not preserve the old pose-selection behavior. A second grasp recording, 20200813_155633, camera 932122062010, lost 0.09918 AUC as the primary registration diverged from frame 41. Line traces reproduced the original and experimental trajectories exactly. [Foam brick control](20200813_155922-base.json.gz) · [Foam brick range filter](20200813_155922-range.json.gz) · [Second grasp control](20200813_155633-base.json.gz) · [Second grasp range filter](20200813_155633-range.json.gz)

The earlier pixel audit found that all rejected sensor readings with a matching reference surface missed that surface by more than 50 mm. The pose results show that removing those readings can still change which estimator wins. Both implementations are excluded from release promotion. The separate bearing-only candidate had zero severe rotations over the same roster. [Pixel audit](../verified-extent-all-pixels.json.gz) · [Bearing-only trajectories and scores](../../grasp-gap-motion/README.md)

The new experimental SDK at `7c1601e` performs range-constrained inference only after the ordinary SDK and bearing recovery abstain. It estimates the current pose from disjoint fitting and checking cells, checks depths at earlier matched pixels, and requires agreement with a second earlier view. It stores at most eight cropped anchors and uses the existing pinned flow model. The original RGB-D inputs continue through the primary tracker. Its evaluation includes the 20 affected development tracks first, then the 30 targets from four previously opened transfer recordings, all 202 original development tracks and two moving-camera recordings. [Replayer](../transfer_reentry.py) · [Independent scoring](../score_transfer.py)

[Registration-only scores](registration-range-d5bfc50-scores.json) · [Changed frames](registration-range-d5bfc50-changes.json) · [GPU trajectories](registration-range-d5bfc50-trajectories.tar.gz)

[Full-filter scores](verified-object-range-1c2d339-scores.json) · [Changed frames](verified-object-range-1c2d339-changes.json) · [GPU trajectories](verified-object-range-1c2d339-trajectories.tar.gz)

The integrated branch at `b8581bd` reproduced the bearing-only scene scores on both opened YCB-M recordings. It added 35 clamp poses and one can pose, with zero rotations above 90°. On the foam-brick diagnostic, its entire trajectory matched the disqualified registration-only candidate, including all 23 severe errors. [Paired moving-camera scores](combined-moving-scores.json) · [Changed frames](combined-moving-changes.json) · [Raw moving-camera trajectories](combined-moving-trajectories.tar.gz)
