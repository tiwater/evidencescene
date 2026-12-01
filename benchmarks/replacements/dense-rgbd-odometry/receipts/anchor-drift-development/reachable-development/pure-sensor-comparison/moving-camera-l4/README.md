# Reserved moving-camera comparison on L4

The pure-sensor SDK at fb3fe81 and pinned native BundleTrack use the measured L4 worker identities from the pure-sensor DexYCB registration. The nine reserved scenes contain 1,582 camera frames and 189 target streams. Public masks establish that 43 targets appear at least once and 146 never appear. Neither historical 22-scene development collection contains a reserved scene. These counts use public observations. [Freeze and scene names](freeze.json) · [Packet roster](plan.json.gz) · [Worker identities](workers.json)

The package adds the frozen moving-camera driver, paired collector, identity verifier and registered split to the exact SDK archive. Preparation regenerates the packet roster from RGB, depth, public masks and calibration, verifies every packet digest, and reuses the shared staged packets. The collector runs each tracker in a fresh process on the same device and boot and determines which goes first from the packet and target hash. It records both trajectories, decoded observation digests, update timings, cold start, stream time, sampled process VRAM and peak RSS for every visible target. Each completed pair can be copied back immediately and verified on retry. For never-visible targets it records both omissions without initializing a tracker.

With the registered L4 runtime and native libraries already installed, extract the package to a worker directory and point the collector at the staged observation packets. Supply the absolute path of a directory containing the packet basenames. One invocation processes every target in one packet. To resume a subset, append its target names.

```sh
bench=benchmarks/replacements/dense-rgbd-odometry
export PYTHONPATH="$worker:$worker/$bench:$worker/benchmarks/competitors/2026-11-21-public-suite"
python "$worker/$bench/publication_pair.py" "$assets/plan.json.gz" "$assets/workers.json" \
  "$packets" "$worker" "$pairs" "$packet_sha"
```

The local smoke check ran both packaged workers on 165 generated never-visible observations and verified that a retry preserved the returned archive. A visible GPU run is still required to exercise tracking on the registered L4. The offline scorer requires every one of the 189 matched pairs before it reads reference data, checks archive and staged-label hashes, and writes the scored outputs atomically to a new directory. Run these commands from the environment containing the benchmark dependencies.

```sh
python "$assets/smoke.py" "$assets"
python "$assets/score_complete.py" "$cache" "$pairs" "$original_ycbm_archives" "$new_output"
```

The expanded-source SDK has a separate registration. Each result must name its own SDK and hardware lock.
