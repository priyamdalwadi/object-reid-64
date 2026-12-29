# Adjusting fingerprints for variation among nearby training views

[Hariharan, Malik and Ramanan](https://vision.ics.uci.edu/papers/discriminative-decorrelation-for-clustering-and-classification-2012/) motivate covariance adjustment. Earlier [bank whitening](bank_whiten.md) used a shared second moment. Here adapt each enrollment and each query to nearby examples independently. Two reviewers approved. They favor strength 4 because strong suppression may remove identifying detail.

Follow [cyclic](probe_gallery.md) throughout. After original .5 centroid subtraction take top 32 bank views per neural branch by the original attention, stable index ties. Initial signs determine enrollment attention, continuous projections determine query attention. Renormalize selected weights and center on the selected weighted mean. Let C be their weighted population covariance. Solve (I + strength C) v = original residual direction and normalize v. Use signs for enrollment, continuous queries. Compare zero, both roles at 4 (primary) and 16, enrollment only at 4 and query only at 4. No extra per-record fields. Preserve appearance bytes. Refit both heads, cyclic offsets and gates for each arm.

Check zero parity, query-only record identity, low-rank vs direct solve, effective support, inclusion of the same fitting ID, bit flips, direction changes, runtime, paired results and hindsight. The opposite development half supplies bank views and also participates in fitting offsets, never scoring itself as evaluation. Same 387 reused products, 22-entry first and rolling galleries, >=85% accepted at +/-90 and both errors <1% at 64 bytes. No independent validation.

## Results

Run local_cov.py. [Decisions](local-cov.csv), [thresholds](local-cov-audit.csv), [paired changes](local-cov-paired.csv), [computation](local-cov-cost.csv). Zero parity and direct solves passed. First denominators 1408 known and 1688 absent. Rolling denominators 68112 known, 91672 absent and 3447136 wrong pairs.

|Arm|First hits / unfamiliar|Rolling rank first|Accepted correct|Unfamiliar by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|67104|58224|877 + 750|6666|46|55455|
|Both 4|1195 / 19|67183|57050|740 + 761|3432|98|55400|
|Both 16|1184 / 11|67224|56188|621 + 574|4356|50|55342|
|Enrollment 4|1213 / 19|67168|58314|791 + 898|5720|86|55419|
|Query 4|1204 / 17|67119|57883|809 + 696|6006|34|55427|

Both 4 gained 853 correct decisions but lost 2027 and introduced 332 unfamiliar accepts while preventing 458. Both 16 ranked 120 more queries correctly but lost 2036 net accepted hits. Query 4 fell 13 hits short and exceeded the unfamiliar allowance by 589. No variant improved the hindsight ceiling. Keep cyclic.

Across non-bank inputs including training, calibration and development, strength 4 moved enrollment directions by 2.30 degrees on average and changed 1.32% of signs. The 32 closest views covered 11.69 distinct IDs with effective support 14.97 views. Query figures were 1.54 degrees, 11.62 IDs and 12.49 effective views. Bank inputs always retrieved their own identity, reducing effective query support to 5.79. These are fitting inputs only. The batched selection and solution averaged approximately 76 microseconds per query branch on this PC excluding the original attention and encoder. Shared work is charged separately to each strength. No timing claim for edge hardware or independent validation.
