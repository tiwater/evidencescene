# Measured target support where only one tracker issued a pose

This audit retains all 359 disagreement frames across the 202 opened DexYCB tracks. For each masked sensor pixel with a nonzero range, the offline reference test measures agreement to 10 mm with the projected object mesh. The credited AUC contributions use the original full-panel recording weights.

| Ranges agreeing with the target | Native-only frames | Native AUC credit | SDK-only frames | SDK AUC credit |
| --- | ---: | ---: | ---: | ---: |
| Zero | 30 | 0.000843 | 72 | 0.004213 |
| 1–11 | 2 | 0.000065 | 1 | 0.000060 |
| At least 12 | 104 | 0.002804 | 150 | 0.008980 |

On the 104 native-only frames with at least 12 matching ranges in the current view, native earns 75.5% of the total native-only credit. The count measures current-view geometry. Establishing correspondences to a correctly anchored earlier view is a separate requirement. The public-input observations were written before reference checking and the published credit was reconciled against the framewise paired evaluation. [Public observations](observed.json) · [All reference checks](frame-scores.json) · [Totals](summary.json)
