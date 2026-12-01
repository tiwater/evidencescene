# Rigid motion measured at both ends of a correspondence

Using the 48 opened grasped tracks and all 101 outstanding gaps in the frozen SDK, 106 of 645 source-to-target edges had at least 12 correspondences with range at both ends. Two held spatial fits accepted 34 relative motions on 13 frames. Five frames had accepted motions from sources at least four observations apart. Two frames had agreeing absolute poses. Both were in one recording.

| Added frame | SDK ADD / rotation | Native ADD / rotation | Same relative motion with true source pose, diagnostic |
| ---: | --- | --- | --- |
| 71 | 35.3 mm / 44.7° | 49.3 mm / 166.9° | 1.33 mm / 5.62° |
| 73 | 34.8 mm / 45.1° | 49.8 mm / 169.1° | 1.96 mm / 6.26° |

The source substitution uses frame-zero gauge alignment in an offline scorer. Across all 34 fitted edges, median ADD changed from 32.28 mm to 2.89 mm and median rotation error from 50.25° to 5.15°. Thus accurate local measurements can inherit substantial error from an already drifted source. Temporal separation alone allowed both sources to share a large bias. The public-input variant raised recording-weighted AUC by 0.000361 versus the frozen tracker on this panel. It remains experimental.

[Public trajectories and fitted edges](trajectories.tar.gz) · [Paired scores](scores.json) · [Source substitution](source-error.json)
