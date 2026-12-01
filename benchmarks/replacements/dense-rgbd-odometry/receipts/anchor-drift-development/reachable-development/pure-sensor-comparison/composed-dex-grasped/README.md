# Grasped objects on the original DexYCB development recordings

This comparison enrolls all 48 previously opened grasped targets from the original 202-track development panel. The 48 are disjoint from the 60 previously replayed transfer targets. The complete grasped-target roster and its existing flow decisions were fixed before these same-GPU comparisons. Each recording contributes equally to the paired AUC difference. Resampling subjects gives a descriptive interval on this two-person development sample.

Each target receives three fresh processes on one RTX 5090 and boot in stream-hash order. Both native modes use the source, binary, checkpoint and configuration identities from the eight-recording comparison. The SDK retains its frozen measured-flow and first-view initialization rules. Misses earn zero credit. Accuracy, coverage, severe rotations, end-to-end throughput, cold response and peak process memory are recorded for each arm.

[Collector](../../../moving-camera/native-development/shared-start-errors/combined_dex_native.py) · [Previous 60 targets](../combined-dex-native-additional/README.md)
