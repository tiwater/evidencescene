# Sparse first observations on five natural recordings

The fixed first-observation selector was transferred to two previously opened and three previously used validation YCB-M recordings. All 105 scene/object slots were enrolled. Of these, 26 targets were visible and each was replayed in both configurations in isolated processes on one RTX 5090. The remaining 79 slots never had a visible mask. The public-input collector verified the decoded streams and saved both trajectories before scoring with the original annotation and mesh archives.

| Measurement | Primary | First-view selector |
| --- | ---: | ---: |
| Targets with a first-view pose | 15 / 26 | 24 / 26 |
| Targets eventually tracked | 26 / 26 | 26 / 26 |
| Scored poses from first visibility | 2,391 / 4,311 | 3,814 / 4,311 |
| Scored poses from first common pose | 3,951 / 4,300 | 3,965 / 4,300 |
| Rotations over 90° from first common pose | 1 | 1 |
| End-to-end decoded frames/s | 42.85 | 15.38 |
| Sampled peak process VRAM (MiB) | 522 | 1,228 |
| First response p50 / p95 (s) | 0.21 / 0.27 | 0.25 / 4.01 |

All nine new first-view poses came from the two recordings with sparse initial depth. In three other recordings the primary initialized every visible target. Missing the first-view gauge earns zero stream credit in the first-visible score. Recording-mean paired AUC rose by 0.18836 with a scene-bootstrap 95% interval of [0, 0.41492]. Starting at the first pose both trackers returned reduced the gain to 0.00438 [−0.00033, 0.01348]. The latter interval spans zero. These reused scenes measure transfer during development.

The measured handoff switched all nine alternate-owned streams back to the primary after establishing a common coordinate transform. First-visible coverage was 3,800 / 4,311, 14 fewer than keeping the alternate. Its AUC difference relative to keeping the alternate was +0.00087 [−0.00259, 0.00520]. All 52 original raw worker returns passed SHA-256 verification. [Enrollment and public decisions](manifest.json) · [Trajectories](trajectories.tar.gz) · [Independent scores](scores.json) · [Verified reference hashes](reference-hashes.json)
