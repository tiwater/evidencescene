# Is short-range residual twist measurable?

The first-view geometry check admitted 12 of 48 opened grasped tracks. The table measures the error of a relative angular increment. It compares both predictions on exactly the pairs for which the public-input estimator returned an angle. The reference projects the correctly aligned annotated orientation onto the fitted first-view cylinder axis.

| Frame lag | Measured / reference pairs | Zero increment MAE | Measured increment MAE | Measured / reference pairs for changes ≥15° |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 779 / 862 | 0.86° | 1.06° | 3 / 4 |
| 2 | 710 / 850 | 1.15° | 1.42° | 3 / 8 |
| 4 | 578 / 826 | 1.36° | 1.71° | 4 / 16 |
| 8 | 424 / 778 | 1.68° | 2.11° | 2 / 30 |

Adding every measured increment increases error at every lag. For the 17 measured adjacent-frame pairs with a reference change of at least five degrees, the mean error falls from 9.05° to 6.31°. Reference-angle selection uses labels and cannot trigger a runtime correction. The longer lags lose coverage rapidly during large turns. Lag windows overlap and the rows cannot be pooled as independent trials.

[Public edges](edges.json.gz) retain the source and target indices, native-range matches, spatial-fold counts and supported angular increments. [Scores](scores.json) retain all three magnitude strata and their denominators. From the frozen SDK environment run [incremental_twist.py](../incremental_twist.py) with `capture CACHE OUT` and then `score CACHE OUT`.
