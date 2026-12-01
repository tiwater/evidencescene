# Laval Vicon development comparison

The enrollment comprises Clock Hard, Clock Full and Cookiejar with the registered SAM2 foreground masks. Each stream runs with the composed SDK at 54a50ea, pinned native online pose and pinned native full audit. The source bundle and weights match the isolated SDK replay. The GPU worker receives chronological RGB, mask, depth and camera calibration. The score stage uses the Vicon reference and 100,000 surface samples from the registered object mesh. Missing poses earn zero credit, and the gauge is fixed at frame zero.

For each recording, sorting the SHA-256 of the recording name, a slash and the arm name selects the order. Each arm runs in a fresh process. Stream timing covers observation loading, tracker construction, decoding, inference and delivery of the last pose. It excludes process startup and shutdown. The native worker uses the same source, checkpoint, build and configuration as its DexYCB control. Clock Hard and Clock Full depict the same object, so all three individual comparisons are reported.

[Worker and independent scoring](../../../moving-camera/native-development/shared-start-errors/composed_laval.py) · [Frozen SDK](../composed-worker/)
