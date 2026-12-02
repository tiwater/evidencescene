# Selective exterior-depth filter

SDK commit `0857cdb` preserves the raw RGB-D observation, comparing earlier exterior measurements only inside primary registration. It stores two historical views. Depth coincidence alone cannot trigger exclusion. The camera must also pass RGB stationarity checks and both spatial folds must show a median range displacement. The parent was `889d891`.

| Opened diagnostic | Parent AUC | Filter AUC | Poses returned, parent → filter | Independent errors |
| --- | ---: | ---: | --- | --- |
| Drill | 0.65127 | 0.66816 | 54 → 53 of 71 | Frame 53 changed from 164.50 mm to an abstention. Frame 54 changed from 164.79 to 32.03 mm. |
| Clamp | 0.59929 | 0.57281 | 69 → 69 of 69 | Frame 37 changed from 292.95 to 76.71 mm. Errors elsewhere reduced overall accuracy. |

On four additional previously locked development recordings every pose and abstention was identical across 30 object streams (2,172 input positions, 2,051/2,142 scoreable poses returned). On the two moving-camera controls all 341 output positions were also identical. The release coverage and aggregate accuracy requirements remain open. [Paired GPU replays](trajectories.tar.gz) · [Verification, independent scoring and per-frame changes](verified.json) · [Mug](025_mug/scores.json) · [Scissors](037_scissors/scores.json)

The standard isolated test suite passed all 212 tests. Enabling the optional learned bootstrap model triggered the same pre-existing first-frame abstention assertion on both parent and candidate. The GPU replays included the configured learned models. An initial experiment-stage harness symlink resolved into the wrong SDK tree. Its source-identity check failed; that trial was excluded and the replays used verified sources. [Test configurations and log digests](suite.json)

Across the complete 48-target grasped panel, this filter eliminated all three SDK publications with ADD of at least 100 mm. Native BundleTrack had 102 such errors. The filter also lost one pose and worsened ADD on 72 of 82 changed, jointly issued frames. It published 3,332 of 3,436 poses against native's 3,348, with zero versus 108 rotations above 90°. The recording-balanced AUC advantage over native was 0.02530 (two-development-subject bootstrap 0.00941–0.04120), slightly below its parent's 0.02548. This evidence favors keeping it experimental. [All trajectories and scores](../certified-exterior-grasped/) · [Every change](../certified-exterior-grasped/challenger-errors.json)
