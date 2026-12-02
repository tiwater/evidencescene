# Direct RGB-D odometry during tracking gaps

Open3D's CUDA hybrid odometry aligned earlier and current foreground depth and intensity in both directions. The fit started from the change in the median measured 3D point. Source grid cells reserved from each directional fit supplied a depth and color check. A second variant challenged each accepted pose with six rotated alternatives. Both variants kept the existing two-ended measured-flow supplements.

| Development panel | Tracks | Missing primary poses | Existing flow poses reproduced | Additional odometry poses |
| --- | ---: | ---: | ---: | ---: |
| Grasped targets | 48 | 94 | 2 | 0 |
| Other original targets | 154 | 641 | 4 | 0 |
| Additional recordings | 60 | 360 | 10 | 0 |

A calibrated synthetic 11.25 mm horizontal translation yielded 10.47 mm on the horizontal axis. A uniform circular plane failed the rotation challenge. Across all 262 real tracks the base acceptance rule found no extra poses. Of the 377 source-to-current attempts in that rule, 267 produced no fit, 101 failed forward/backward agreement, four pairs in each of two panels lacked reserved depth samples, and one failed the reserved-sample check. The counts concern attempted pairs. Many missing frames had insufficient observable material even to attempt alignment. Existing flow accounted for all 16 scored additions. The long grasped-object interruption remains unresolved.

[Supported RGB-D decisions and scores](supported/) · [Rotation-challenged decisions and scores](challenged/) · [Collector and calibration tests](../../../moving-camera/native-development/shared-start-errors/hybrid_gap_odometry.py)
