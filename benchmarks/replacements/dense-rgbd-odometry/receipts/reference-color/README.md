## Frozen reference color projection

Candidate `b897d381b81ebb0b078b02ea1ee962d123a9021d` applies the accompanying patch to `39f3b81`. Registration normally discards chromatic edges when it converts RGB to luminance. This trial computes a single linear RGB projection from spatial gradients between adjacent depth-supported object pixels in the initial observation and retains it throughout tracking. Both previous and current views use this same projection. A constant first view uses the standard luminance weights.

Evaluate the same 28 registered development conditions as the joint reprojection trial with identical mask, calibration, mesh and trajectory scoring rules. The appearance projection receives only registered RGB, depth and the supplied target mask. No subsequent frame, object identity or sequence metadata enters its selection. The production SDK and official test partitions remain outside this experiment.
