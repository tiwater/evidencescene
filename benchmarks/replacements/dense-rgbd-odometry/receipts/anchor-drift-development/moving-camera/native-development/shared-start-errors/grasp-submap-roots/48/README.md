# Error carried forward from a grasp seed

On 48 opened DexYCB tracks, the frozen SDK initialized eight grasp submaps in four tracks. Fifty issued poses came from these submaps. The instrumented replay matched the archived trajectory and baseline score for every enrolled track.

| Seed used for the same measured local motion | Median ADD over 50 affected poses | Median rotation error | Full 48-track mean ADD AUC |
| --- | ---: | ---: | ---: |
| Issued seed | 76.79 mm | 65.24° | 0.854814 |
| Independent hand witnesses | 76.79 mm | 65.24° | 0.854814 |
| True seed in frame-zero gauge, diagnostic only | 45.62 mm | 30.71° | 0.859596 |

All three arms cover 3,335 of 3,436 scored frames and have zero issued rotations over 90°. The AUC in the table gives each track equal weight. The drill recording contributes 36 of the 50 affected poses. All four affected tracks improved with the true seed. One seed qualified under the hand-witness rule, but its submap never contributed an issued pose. This rule therefore supplied no correction. The residual error with correct seeds warrants testing local motion independently.

The raw public-input captures are in [sensor-captures.tar.gz](sensor-captures.tar.gz). [scores.json](scores.json) records the original packet and capture hashes, the exact issued poses affected, the seed errors and offline substitutions. [score_grasp_roots.py](../../score_grasp_roots.py) verifies provenance and reproduces the three arms using the opened development references.
