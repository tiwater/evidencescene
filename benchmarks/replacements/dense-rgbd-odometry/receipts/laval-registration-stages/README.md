## Within-frame pose changes against Vicon

A fresh CUDA SDK replay copied each proposed pose without changing the solver. On all 704 input frames the observation hash and published pose sequence matched the existing qualification. Vicon and the scoring mesh were opened only after the trajectory file was written. The reported change is the later error minus the earlier error on frames where the matrices differ. ADD uses the original 100,000 surface samples and one frame-zero gauge. Relative rotation uses the previous published pose and adjacent Vicon motion.

| Mean ADD change on changed frames (mm) | Clock-hard | Clock-full | Cookiejar |
|---|---:|---:|---:|
| Local seed to locally refined pose | −0.237 (202) | −0.475 (204) | −0.081 (295) |
| Local pose to descriptor proposal | +0.569 (5) | +0.116 (6) | −0.449 (25) |
| Descriptor stage to final edge refinement | +0.033 (167) | −0.155 (177) | +0.413 (159) |

Counts are shown in parentheses. The local refinement decreased mean one-frame relative rotation error on all three actions. Cookiejar's final edge step reduced mean one-frame rotation error by 0.209° while increasing absolute ADD on those frames. These measurements compare proposals from the same evolving tracker state. A complete rerun is needed to measure how changing a stage affects future observations and retained views. [Trace and scoring code](../../audit_laval_registration.py)
