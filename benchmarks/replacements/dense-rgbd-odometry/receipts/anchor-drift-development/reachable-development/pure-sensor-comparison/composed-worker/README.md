# Portable composed GPU worker

The source bundle contains the pinned primary and alternate tracking implementations, their repository license files, the registered RGB-D replay drivers and a standalone command. It keeps checkpoints external and verifies their SHA-256 hashes before either tracker runs. The SDK uses the same public target mask, registered RGB, measured depth, calibration and chronological timestamps as the development comparison. The moving-camera command is limited to the five opened transfer recordings.

Extract the bundle in an empty directory. In the benchmark CUDA Python environment, run the command below with the registered packet, integer target label and local weights. The packet filename includes its SHA-256 digest as produced by the DexYCB packer.

```sh
python composed_entry.py dex "$packet" "$target" "$output" \
  --flow "$raft_weights" --hand "$hand_landmarker" --depth-model "$metric_depth_directory"
```

For moving-camera replay, use the staged inputs directory, target class string and registered recording name.

```sh
python composed_entry.py moving "$inputs" "$target_class" "$output" --scene "$scene" \
  --flow "$raft_weights" --hand "$hand_landmarker" --depth-model "$metric_depth_directory"
```

Two builds produced identical archive bytes. The independent replay runs with Python isolated mode outside the project worktrees. Its report records every loaded project module and compares the returned matrices, omissions, initialization choice, handoff witness and added flow measurements to the original registered returns. [Source bundle](worker.tar.gz) · [Verification and weight fingerprints](verification.json) · [Isolated replay outputs](portable-returns.tar.gz) · [Deterministic packer](../../../moving-camera/native-development/shared-start-errors/pack_composed_worker.py)

The isolated replay rebuilt the C extension from the packaged source under a fresh XDG cache. The benchmark's MediaPipe and protobuf overlay preceded the general site packages. The DexYCB replay exercised four flow additions in 74 observations. The 168-observation moving-camera replay initialized with the alternate backend and completed a measured handoff. Archive SHA-256 is `c6eabdb95bebf65857a0192f52eeea3f83d7210ddc82cb1c3e7086ba5199da79`.

The hand delegate loaded MediaPipe 0.10.21 with protobuf 4.25.9. The general environment's protobuf metadata reported 7.35.0. Selecting that other build ahead of the hand overlay caused hand-landmarker initialization to fail. The import check resolves the actual module file, verifies its ownership against the installed wheel record and fingerprints the native extensions. The report covers the Python runtime and 15 imports. [Imported dependency versions and binary hashes](installed.json) · [Recompute in the worker environment](../../../moving-camera/native-development/shared-start-errors/fingerprint_composed_environment.py)
