## Depth sample multiplicity trial

Frozen tracker commit `5d24db36d167b35de4eb1faa0c27703894947236` applies the accompanying patch to `b5eb167`. Multiple keyframe correspondences can read the same current depth pixel. In the last two rigid fits, the sum of fit weights for that pixel is one. Subpixel matches keep their individual 3D residuals. The initial PnP and first rigid fit retain their existing estimators. Every recording uses this same rule.

The development matrix comprises all three Laval trajectories and all nine YCBInEOAT sequences under reference and shared generated masks. Compare the frozen CUDA control and archived BundleTrack on identical input hashes, reporting failure-inclusive ADD AUC, pose availability and published rotations exceeding 90°. The ongoing independent Colab comparison measures the production control. Reserved scene groups are outside this trial.
