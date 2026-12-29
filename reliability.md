# Does the stored band profile tell us when a match is trustworthy?

Two agents reviewed this development experiment before scoring. [Quality-dependent fusion](https://stt.msu.edu/~sdass/papers/Nandakumaretal_QualityFusion_ICPR2006.pdf) and [boosted re-identification](https://www.sciencedirect.com/science/article/pii/S0031320319301979) motivate conditioning on the information within each sample. We test our own binary pair classifier. The [previous bound](monotone_bound.md) requires changing the evidence or ranking to escape the ceiling. Hypothesis: texture and colour variation help interpret a small difference on a plain versus patterned product. Tree score saturation could hurt unfamiliar rejection.

Use [pose fold](pose_fold.md) cached data, roles and serialized records. Replay both archived smooth heads (one and four starts), train two histogram gradient boosting classifiers on the four training starts. Use 240 products, both query directions, all 39 same-panel nonmates, balanced positive and negative total weights, each query equal. Fixed 160 iterations, rate 0.06, seven leaves, depth three, minimum 40 samples per leaf, L2 2, seed 2026, no early stopping. First use 15 existing columns alone. Then append per-band validity and absolute log differences plus each side's profile mean and standard deviation across valid bands. Use only decoded gallery bytes and query features. No change to 64 bytes per ID.

Use logits, reject top ties, calibrate separately at start zero on 240 calibration products with at most 823 false pairs and confidence strictly above every unfamiliar winner (top plus half gap). Report first and cyclic 22-product galleries by category and start, ties, rank, errors, paired gains/losses versus four-start smooth, serialized head sizes. The 252 original and 387 extra development products are reused. No new holdout. Rolling searches are dependent. Keep both error rates below 1% and require at least 85% correct accepted at +/-90 degrees.

## Results

Run [reliability.py](reliability.py) from CameraLab after pose_fold. [Full counts](reliability.csv). Both archived controls reproduced every count. Each tree model trained on 1920 genuine pairs and 74880 nonmates. The shared pickled heads occupy 144994 bytes for trees and 197245 for quality versus 921 for the scaler and linear weights. These exclude feature extractors and shared projections. No device timing was measured.

| Head | Original correct /11088 | Extra correct /68112 | Extra unfamiliar /251432 | Extra false pairs /6961856 | Extra top ties |
|---|---:|---:|---:|---:|---:|
| Smooth one start |9218|41023|2102|40106|0|
| Smooth four starts |9010|39697|1771|47256|0|
| Trees |9693|38899|3377|55066|1391|
| Trees with profile quality |9342|32994|1642|58652|440|

Trees cleared the original pooled targets (87.42%, 39/10080 unfamiliar, 1430/454608 false pairs) and original first galleries (228/264, 2/240, 36/10824). On extra categories trees gained 4677 hits over the matched control and lost 5475. Unfamiliar accepts exceeded budget both pooled (3377/251432) and first (47/2392). Quality features reduced pooled unfamiliar accepts but lost another 5905 hits net. Even the one-start reference accepted 993/24120 unfamiliar stool searches. Pooled rates hide category failures.

Do not advance these heads to independent validation. All rankings still put the correct ID first more than 94% of the time on extra categories. A useful next test would estimate whether the winner is reliable from its individual cue advantages over competitors. This study changed pair scoring and kept the same two-score confidence rule.
