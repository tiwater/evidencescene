# Rigid motion from a measured plane and an image homography

This development experiment enrolls all 202 original and 60 additional DexYCB tracks. It preserves primary poses and existing measured-flow additions. On an unresolved observation it tries the latest, fifth-latest and first primary anchors in that order. Kornia LoFTR uses the fixed outdoor checkpoint from native BundleTrack. It runs only on masked foreground correspondences. The source and target surface planes are fit independently from foreground sensor ranges.

A homography maps the tangent plane by a rotation and uniform scale. The implementation recovers this rotation, then uses the signed plane distance to recover translation. The two image folds must agree on orientation and object position. A candidate has to explain withheld pixels and available physical ranges. Forward and reverse fits must agree before it can return a pose. The synthetic test checks recovery of nonzero three-axis rotation and metric translation for both signs of the homography scaling, and rejection of anisotropic scaling. Development labels are used after collection to score the saved decisions.

[Collector and synthetic check](../../../moving-camera/native-development/shared-start-errors/metric_plane_motion.py)
