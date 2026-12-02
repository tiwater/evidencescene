# Can short motion estimates correct an issued pose?

The registered temporal-consistency rule changed seven poses across four of the 48 opened grasped tracks. Two changes reduced ADD and five increased it. The largest improvement was 50.98 to 45.90 mm. The largest regression was 3.82 to 5.86 mm. The recording-weighted AUC change against the unmodified SDK was −0.00000694. Both arms issued 3,335 of 3,436 labeled poses and had zero rotations over 90°. This rule was rejected for the tracker.

[decisions.json](decisions.json) contains all public-input decisions, saved before scoring. [scores.json](scores.json) contains all changes and baseline/variant scores, using the original object mesh and frame-zero gauge. To reproduce, run [local_twist_correction.py](../local_twist_correction.py) first with `observe CACHE` and then with `score CACHE` in the development scoring environment.
