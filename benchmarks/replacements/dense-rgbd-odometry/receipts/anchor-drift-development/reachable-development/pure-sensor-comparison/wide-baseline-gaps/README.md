# Recovering missing DexYCB poses from earlier views

Five experiments used the 202 original development targets and all 60 targets from eight additional, previously opened recordings. Every primary pose was preserved. A new output had to be supported by earlier public observations and the current registered RGB-D image. Each experiment saved its poses, source references and rejections before comparison with the labeled object mesh. The last column below counts additions on the four-recording, 30-target panel with an existing native comparison.

| Measurement rule | Added scored poses on 262 tracks | Added on the 30 native-matched tracks |
| --- | ---: | ---: |
| Existing two-ended measured RAFT | 16 | 7 |
| LoFTR, fits in both depth directions | 0 | 0 |
| LoFTR, agreement between two source views | 2 | 1 |
| Multiview map, measured range | 1 | 1 |
| Multiview map, triangulated range | 1 | 0 |
| Multiview map, both sources of range | 1 | 1 |
| Local rigid RGB-D fit from a primary pose | 10 | 2 |
| Local rigid RGB-D graph with two agreeing paths | 0 | 0 |
| Temporal landmarks, foreground or foreground plus contact support | 0 | 0 |
| Existing RAFT plus a single added crop-angle hypothesis | 18 | 8 |
| Existing RAFT plus confirmation at two crop angles | 16 | 7 |

Across the experiments there were 23 distinct scored frames with additional poses, seven beyond the existing measured-flow rule. On the original native-matched 30 targets the methods collectively added only one distinct frame beyond its seven. Every added scored rotation was within 45° of reference. The union counts diagnostic outputs from alternative algorithms. A deployed system would need a causal selection rule and its own runtime measurements.

The transformer matcher used the same frozen outdoor LoFTR checkpoint as native BundleTrack. The multiview experiment used measured or triangulated points from several earlier views to fit the current image. The local graph allowed latent poses while requiring two different primary roots to agree before publication. The temporal landmark experiment sought physical points supported by three earlier ranged observations, including an optional ring around the moving target. The rotated-flow experiment mapped every match back into the original sensor coordinates before using native depth. None of these tests recovered the long newly exposed object surface after its rapid rotation. [Unique-frame audit and per-method hashes](cross-method-audit.json) · [Multiview map](../multiview-gap-map/) · [Local graph](../local-rgbd-gap-graph/) · [Temporal landmarks](../temporal-gap-landmarks/) · [Rotated flow](../oriented-gap-flow/)
