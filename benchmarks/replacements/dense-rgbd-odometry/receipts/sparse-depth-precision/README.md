# Sparse depth and pose uncertainty

The default RGB-D tracker creates each new sparse view by lifting measured corner pixels into 3D and transforming them into the object gauge at the estimated pose. It measures tracked pixels again in subsequent depth frames. We altered sparse measurements and their rigid fit separately, leaving dense refinement, masks, calibration and the comparator fixed.

The opposed-pair variant (f59ab25) takes a median of the center measurement and four opposing inverse-depth interpolants. A pair requires measured foreground support on both sides within 9 mm of the center. Perspective projection makes inverse depth affine on a plane. The directional variant (79879f3) averages the same interpolants with a Cauchy weight based on their disagreement with the measured center. Its scale is 2 mm. Neither policy depends on object or sequence identity.

The fixed bearing/depth fit (bfa7e13) starts at the default metric rigid fit after the same robust inlier selection. It minimizes normalized reprojection and axial depth errors for two iterations with 1 px and 3 mm scales. The measured-precision variant (340a874) estimates scales from residual median absolute deviations and uses a Huber weight. The two fits preserve the original landmark measurements.

## Controlled measurements

The synthetic surface test samples a tilted plane with 8% missing depths, integer-millimeter quantization and steps of 0, 6 or 25 mm. At 1 mm added noise, plane RMSE fell from 1.050 mm to 0.628 mm with the median and 0.533 mm with directional weights. On the two columns beside a 6 mm step, RMSE rose from 0.994 mm to 2.000 mm and 1.179 mm, respectively. A local reduction in noise can introduce geometric bias at object boundaries.

The rigid-motion experiment perturbs both ends of 40 correspondences at two object extents, two focal lengths and three axial noise levels, with 80 seeds per cell. Each cell reports the mean 3D error on the original noiseless landmarks. With 100 mm extent, 800 px focal length and 8 mm depth noise, the default, fixed and measured fits gave 2.421, 1.481 and 1.120 mm respectively. At the same extent with 280 px focal length and 1 mm noise the corresponding errors were 0.621, 0.670 and 0.643 mm.

## Sparse-only natural motion

Across nine YCBInEOAT reference-mask development sequences, we took every hundredth frame as a fresh identity anchor and measured motion one and 15 frames later. Pose labels enter during scoring. For the two fit variants all 157 correspondence digests matched the default. At one frame, all three returned 77/80 poses. Median returned ADD was 0.799 mm for the default, 0.592 mm for fixed scales and 0.689 mm for measured scales. At 15 frames, all three returned 68/77 and the medians were 1.268, 1.213 and 1.202 mm. These are independent local fits, without dense refinement or trajectory feedback.

## Full trajectories

On 14 development conditions including the five original deficits, fixed and measured bearing/depth scales each beat the default on eight conditions and beat BundleTrack on nine, the same count as the default. On Cookiejar they reduced failure-inclusive ADD AUC by 0.0237 and 0.0303 respectively. The median depth variant beat the default on nine of these conditions. On reference-mask bleach-hard it raised AUC from 0.8898 to 0.8935, ahead of BundleTrack at 0.8907. Coverage and severe-error totals were unchanged in these 14 conditions.

The interval audit uses the endpoint poses of each *full trajectory*, scored relative to the earlier reference every tenth anchor, at frame separations of 1, 15, 60 and 150. A missing endpoint contributes zero. For the four complete YCB recordings with both masks, equal-condition mean relative ADD AUC at 150 frames was 0.88945 for the default, 0.89471 for opposed pairs, 0.89345 for fixed scales and 0.89506 for measured scales. Each interval resets the evaluation gauge. The global trajectory scores in the scorecards retain the frame-zero gauge.

## Reproduction

Apply the named patch to a clean checkout of 0e0a1e4. The tested commits above identify the same sources. Run the existing CUDA SDK qualification entry points with edge refinement enabled. Each scorecard retains the paired comparator and input hashes. The pose archives are maps keyed by condition. The per-condition hashes in the full-suite files use the uncompressed pose list serialized with Python's default JSON separators.

For the isolated tests use the patched checkout as PYTHONPATH and run `sparse_sensor_synthetic.py surface OUTPUT` for depth changes or `sparse_sensor_synthetic.py pose OUTPUT` for fit changes. Run `sparse_fit_pairs.py SOURCE OUTPUT` for the fixed-stride RGB-D pairs and `score_relative_intervals.py REPLAY OUTPUT.gz` for the full-trajectory intervals.
