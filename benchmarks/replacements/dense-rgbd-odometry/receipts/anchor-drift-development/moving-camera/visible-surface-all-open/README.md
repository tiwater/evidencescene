# Moving-camera development regression check

Across ten previously opened recordings, the new surface recovery check at `3d89994` and the earlier SDK at `14c83fd` returned identical pose entries across all 210 registered object slots. Sixty-one slots contained a visible target. Both implementations published 8,453 of the 10,083 scored observations, with zero published rotations over 90°. [Paired recording results](summary.json)
