# More weight on changes of the same object

Both reviewers approved after the [feasibility audit](probe_offset.md). Extend [probe_tail](probe_tail.md) to rival weights 0, .25 and .5 with ridge 1 or .1. Primary .25 and .1. Previous hindsight motivated this exploratory grid. The opposite risk is boosting unfamiliar lookalikes. Reproduce both .5 controls, keep per-fold feasibility checks, and compare paired changes against each matching midpoint by fold and start. Identical original calibration, 64-byte centroid, +/-90, >=85% correct accepted, both errors below 1%. No independent test.

## Results

Run probe_offset.py --genuine. Both midpoint controls reproduced, and every feasible calibrated point respected its matching hindsight limit. [Counts](probe-genuine.csv), [audit](probe-genuine-audit.csv), [errors](probe-genuine-fit.csv), [changes](probe-genuine-changes.csv).

|Rival / ridge|First correct /1408|First unknown /1688|Rolling correct /68112|Unknown folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight correct|
|---|---:|---:|---:|---:|---:|---:|---:|
|.5 / 1|1160|15|55421|548 + 439|3212|54|55328|
|.5 / .1|1185|22|56709|780 + 562|7018|14|55770|
|.25 / 1|1181|20|56560|887 + 681|3894|150|54027|
|.25 / .1|1174|15|56043|532 + 591|2156|163|54708|
|0 / 1|1150|21|55324|1185 + 725|4554|200|51124|
|0 / .1|1191|32|57925|1803 + 835|7480|331|50268|

The primary gained 2086 and lost 2752 hits against matching midpoint, adding 287 unfamiliar accepts and preventing 506. Genuine-only .1 exceeded the rolling recognition target by 29 hits but missed the first gallery target. It added 1587 unfamiliar accepts and prevented only 291, reaching 2.88%. Even its retrospective two-cutoff maximum falls far below target with the error constraints. None pass. Dependent development searches only. Retain the balanced target as a research direction.
