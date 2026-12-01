# Bounded GPU flow screening

SDK 9c24372 reproduced all 5,656 poses and abstentions of the frozen tracker 74e877a across 78 opened development tracks. Both moving-camera controls also reproduced every output on 341 observations. The isolated build passed 212 tests. [Complete per-track verification](verified.json) · [Raw trajectories](trajectories.tar.gz) · [Mug controls](025_mug/scores.json) · [Scissors controls](037_scissors/scores.json) · [Test configuration](suite.json)

Across 11 preselected tracks and 804 inputs in fresh processes with alternating worker order, process throughput rose from 5.07 to 5.61 frames/s on a shared RTX 5090. Pooled p50/p95 update latency changed from 93.3/514.1 ms to 95.4/447.7 ms. Peak sampled worker GPU allocation rose from 977 to 1,068 MiB. These are single repeats against the serial expanded-source SDK. Native BundleTrack timing for the release requires a separate same-device experiment. [Measurements and worker order](paired.json)
