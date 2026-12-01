# Framewise errors on the 28 supplementary development conditions

We decomposed the original frozen SDK and archived native BundleTrack trajectories using the same annotations and model points as the independent scorer. For each pose, we first aligned the worker's initial coordinate frame to the reference. In the object's coordinate frame we measured the displacement of the model centroid and the displacement of each centered model point due to rotation. Their vector sum recovers the corresponding-vertex ADD. The two scalar distances cannot be added. Missing poses earn zero AUC credit. Paired center and rotation statistics include only frames on which both methods returned a scorable pose.

All 28 AUC values, publication counts and severe-rotation counts were reproduced for each worker. The table covers every condition in which the frozen SDK had lower AUC. The final column divides the labeled frames chronologically into four groups and subtracts native AUC from SDK AUC within each.

| Condition | Median center error, SDK / native (mm) | Median angular error, SDK / native (degrees) | AUC difference by quarter |
|---|---:|---:|---|
| Clock Hard | 15.0 / 9.7 | 5.2 / 4.7 | +0.007, −0.011, −0.041, −0.050 |
| Cracker box reorientation, reference mask | 4.2 / 3.4 | 4.6 / 3.8 | −0.004, −0.006, −0.024, −0.070 |
| Sugar box, reference mask | 16.3 / 16.2 | 10.2 / 5.2 | −0.008, −0.007, −0.027, +0.027 |
| Tomato soup can, generated mask | 5.3 / 5.2 | 11.0 / 9.1 | +0.002, −0.021, −0.001, −0.049 |

On Clock Hard, the SDK's center offset and its performance gap grow more consequential later in the recording. The median offset perpendicular to the camera’s optical axis was 13.23 mm for the SDK and 8.03 mm for BundleTrack. Along the optical axis, their median absolute offsets were 3.60 and 4.73 mm. The final quarter also accounts for the largest cracker-box gap. On the sugar box, the two trackers have nearly the same median center error and the angular error differs substantially. These observations localize the discrepancies. Establishing the underlying algorithmic cause requires a tracking intervention.

Run `measure.py FROZEN_RECEIPT TICOS_ROOT DEX_MODELS WORK/rows.json` in the original scoring environment and gzip the JSON to `frames.json.gz`. Run `summarize.py` to recompute the paired medians and quartiles. [All paired frames and model digests](frames.json.gz) · [Per-condition distributions](summary.json) · [Frame-zero alignment and verification](measure.py)
