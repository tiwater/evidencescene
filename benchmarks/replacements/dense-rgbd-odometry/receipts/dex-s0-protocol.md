# Frozen official DexYCB s0 comparison

Freeze the SDK, primary native comparator, split, measurement, scorer and aggregation at revision `5edb14a67c450527b1c8e7cffa151ed848a5fa89` before opening official test scores. The cloud worker archive SHA-256 is `f6c5f923c8ce9a432b29d0d150ecbeb2afac5d3d23a5307c82d714ce854cea27`. Each target uses the default SDK on CUDA and BundleTrack with the registered full-audit tracking configuration. The online-window variant is a supplementary development experiment. Its outcome cannot change the official comparator.

Include subjects 03–10, the publisher’s 20 s0 test actions per subject, eight cameras per action, every listed object and every frame. This is 1,280 camera clips. All registered tracks enter the coverage accounting. Score both the all-object and grasped-object populations. Both arms receive the identical RGB, depth, intrinsics and provided segmentation. Workers have no fitted poses or models. These results measure tracking conditional on those masks.

Use the first-frame gauge, corresponding-vertex ADD AUC up to 100 mm, zero contribution for missing estimates, and report missing initial reference separately. Report track-mean and frame-mean AUC, published coverage, published rotation errors above 90 degrees, update timing, process RSS and sampled GPU memory. A process crash requires diagnosis and cannot stand for a missing estimate. For each target, both GPU arms must finish on the same physical device and VM boot. Every pair is checksum-verified before reuse.

Retain the original paired trajectories locally. Start independent scoring after all camera clips return. The final aggregation requires a single implementation identity per arm, matching mesh and observation provenance, and the complete camera/target roster. Record all outcomes, including regressions. Later changes informed by these outcomes need independent evaluation data.

[Split and cache](../cache_dex_s0.py) · [Observation-only packaging](../pack_dex_s0_subject.py) · [Paired replay](../replay_dex_clip.py) · [Original-data scorer](../score_dex_pair.py) · [Full-roster aggregation](../summarize_dex_s0.py)
