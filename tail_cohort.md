# Does the winner also match unrelated products?

[Adaptive cohort normalization](https://ieeexplore.ieee.org/abstract/document/10890182/) motivates a local comparison against strong impostors. Our earlier [cohort](cohort.md) used 12 references and changed ranking. Here retain [cyclic](probe_gallery.md) corrected primary scores, winners and gap. Both reviewers approved before training and expect the two-sided .25 adjustment to transfer better than .5.

Use the 252 original correction-fit products and 192 or 195 opposite development products at start zero only as shared references. These are separate from calibration and evaluation by family. They participated in fitting query corrections and the opposite products also supplied centroid bank views. No label or category lookup at inference. For each new query compute the mean of its four strongest corrected raw scores against reference records. For the winning record compute the analogous mean over reference queries, taking each product's stronger side before selecting four distinct spin IDs. Apply query correction once per score. Subtract .25 or .5 times either mean or their average from confidence only. Refit both cutoffs per arm. No per-record offsets stored.

Check cohort source effects, shared storage, comparison counts, raw parity, gate shifts and paired changes. The reference poses may bias effects on oblique starts. Same 64-byte records, +/-90, 387 reused products, first and rolling 22-entry galleries, >=85% correct accepted and both errors <1%. No independent test.

## Results

Run tail_cohort.py. [Counts](tail-cohort.csv), [gates](tail-cohort-audit.csv), [paired and fixed gates](tail-cohort-paired.csv), [reference composition and cost](tail-cohort-cost.csv). The baseline reproduced. All raw scores and rankings were identical before calibration. First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136.

|Arm|First correct / unfamiliar|Rolling hits|Unfamiliar by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|877 + 750|6666|46|55455|
|Query .25|1216 / 29|58397|1088 + 882|7898|14|55069|
|Query .5|1188 / 25|56754|860 + 662|3036|76|54561|
|Record .25|1180 / 22|56413|860 + 721|3718|60|54983|
|Record .5|1185 / 30|56753|860 + 859|3718|79|54342|
|Both .25|1186 / 28|56585|860 + 822|4950|53|55045|
|Both .5|1186 / 25|56647|860 + 653|3036|59|54521|

Both .25 gained 817 hits but lost 2456, prevented 524 unfamiliar accepts but added 579. Without recalibration it produced 60266 hits and 2553 unfamiliar accepts. Fold 0 raw cutoff moved from -.590 to 1.226 and fold 1 from .156 to -.271. None passed. Even hindsight hit counts decreased in every arm.

Of the four strongest reference records, opposite-half products supplied 124/3840 slots for calibration vs 11429/12384 for evaluation. For reference queries the corresponding counts were 63/1920 vs 5280/6192. Mean strongest original vs opposite-half score against queries changed from -3.23 vs -10.85 to -9.92 vs -4.61. Different category coverage and participation in training confound these effects.

The two-sided rule adds 444 or 447 comparisons for a query and twice as many for one winner. Additional shared record storage 28416 or 28608 bytes, plus 2294592 or 2310096 bytes for float64 directions and offsets and byte profiles. Batched scoring and adjustment before top-four sorting averaged 1.40 ms per query and 2.78 ms per candidate record here. These exclude extraction, training and gallery search and do not measure edge latency. No additional per-enrollment state. Keep the control.
