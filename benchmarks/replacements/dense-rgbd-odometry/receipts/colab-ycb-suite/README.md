# Paired Colab RGB-D replays

Each recording contains the CPU SDK, CUDA SDK and CUDA BundleTrack trajectories and an independent scorecard. The nine recordings are a development comparison. Several informed earlier design decisions, including the first cracker-box replay. Their scores cannot estimate generalization to unseen motion.

The workers run sequentially on one Tesla T4, boot digest `51d93d6bc92ce3240d26a312e9fa30f6c882d4745e6ea02a6bf55019736d98a3`. The reference-mask SDK source revision is `feb2502a1e0c1dafd74f67951bb88458754e90fd` and its archive SHA-256 is `d655298a12b6758d39c9e4a00edf518efad501219679fa005a96e8a89b518b13`. The generated-mask archive uses `9e743d7f3a74342fdf69436f31233f8f1c65558c`, SHA-256 `88aee6e1cefd690c5f7435f8eed5a902090550a6fc3359d75e4cc51f0f590d25`. The first recording's environment and native binary manifest are in the adjacent `colab-cracker` directory.

The workers consume registered RGB, depth, calibration and a shared mask. Only the independent scorer reads object poses and mesh. Each scorecard binds the decoded input, mesh and uncompressed trajectory bytes. Missing post-initialization estimates contribute zero to ADD AUC. Report both mask conditions individually. Run `summarize_cloud_suite.py` on a condition directory to verify the entire nine-recording roster before computing its totals.
