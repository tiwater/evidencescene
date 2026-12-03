# EvidenceScene 3.2.0rc1

The v3.2 release candidate lets a viewer and a planning agent work from the same measured target. Both use one `EvidenceSceneRuntime`. The application owns the viewer, transport and robot commands.

## Operator and agent handoff

- A viewer calls `surface_target_view(entity_id)` to get indexed vertices in the scene frame, their observation IDs, their geometry version and the scene cursor. Send that cursor to `select_surface_target` when the operator clicks. An outdated cursor raises `RevisionConflict`, so the application can refresh before accepting another click.
- An agent can assess the exact selection commit and revalidate it immediately before use. A revised selection invalidates the old plan. If tracking is lost, the agent can see the reported reason. Completed assessments can release their pinned snapshots with `release_assessment`.
- Selected-point assessment uses the tracked entity's pose convention to evaluate whether the position is observable. A reset clears camera and observation metadata along with the scene. Readers receive detached JSON payloads for camera and surfel data.

Run `evidencescene scene-handoff --interactive` to select two vertices on a synthetic RGB-D tabletop. Run `evidencescene scene-handoff` for the same workflow as a scripted JSON trace. A separate SO-101 simulator study measured the arm's distance to a revised inspection goal in TRAX. [SDK example](README.md#shared-spatial-state) · [Six TRAX runs](docs/benchmarks/trax-retarget.json)

The [updated paper](papers/evidencescene/evidencescene.pdf) reports the viewer and agent handoff, all six simulator runs, and the two candidate tracking replays.

## Tracking evidence

The candidate includes opt-in overlap and correspondence checks for volumetric fusion. On two YCB development recordings, the correspondence check improved cracker-box reorientation ADD AUC from 0.9173 to 0.9295 and reduced sugar-box YaleHand ADD AUC from 0.8507 to 0.8333. The default fusion-gate setting stays `off`. Full-suite candidate accuracy and speed against BundleTrack remain unverified. [Paired replay measurements](benchmarks/receipts/v3.2-development/fusion-gates.json) · [Comparison protocol](benchmarks/replacements/dense-rgbd-odometry/README.md#v32-accuracy-comparison)

A fresh run of the default tracker reproduced the earlier default trajectory hashes on both recordings. On a shared RTX 4090 D the p95 tracking update took 35.8 ms for cracker-box reorientation and 34.3 ms for sugar-box YaleHand. The tracker returned a pose on all 1,375 scored frames. [Candidate measurements and input hashes](benchmarks/receipts/v3.2-development/rc1-default-tracking.json)
