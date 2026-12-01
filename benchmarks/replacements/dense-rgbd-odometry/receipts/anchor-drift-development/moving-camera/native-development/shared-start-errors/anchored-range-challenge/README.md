# Challenging an issued pose with corroborated paths

On all 48 opened grasped tracks, the graph corroborated 910 alternative poses. In 29 cases the alternative differed from the issued pose by more than 5° or 10 mm. Four passed the two-source, two-fold preference check. ADD improved on one frame and worsened on three, reducing recording-weighted AUC by 0.0000403. Every edge and source decision from the original gap-recovery experiment was reproduced.

Critically, the graph offered no corroborated alternative on any of the 228 issued frames with rotation error above 45°, including all 94 above 60°. The range evidence supporting a pose comparison disappears around the failures it was intended to detect. This rule was rejected. [Public decisions](decisions.tar.gz) · [Changed frames and error coverage](scores.json)
