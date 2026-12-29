# Do related listings distort negative mining?

Two agents reviewed this development diagnostic. [Debiased contrastive learning](https://arxiv.org/abs/2007.00224) motivates checking potentially ambiguous negatives. Transitive metadata links may indicate distinct product variants. Removing them may simply discard hard examples.

Use the original 240 verifier products for all four [cached backbones](open_block.md). Before scoring, build masks from existing family IDs. Compare all 39 same-panel nonmates with two alternatives. Drop every other member of the query's family or drop the same count uniformly without replacement from the 39 candidates in ascending index order, NumPy default RNG seed 2026 in training order. Share each mask across both directions and all representations. Stop on empty rows. Average exponentials over retained negatives only. Keep identical scaler, positives, per-query weights, penalty and 64-byte records. No change to prior neural training. Refit numeric gates as before. Do not filter calibration or evaluation.

Reproduce baseline counts. Check gradients, family and incidental overlap, fraction of strongest rivals from the same family under the baseline (first on ties), paired rank and acceptance changes across the 387 development products, all starts, first and cyclic galleries. Expect stronger neural slopes if related negatives depress the frozen DINO coefficient. Keep 85% recognition at +/-90 and strict 1% error limits. No independent test.

## Results

Run [family_loss.py](family_loss.py) from CameraLab after open_block. [Fits](family-loss-fit.csv) and [paired first and rolling results](family-loss.csv). All controls reproduced. Of 240 training products, 49 had a same-family rival in their panel, giving 450 directed pairs or 900 of 18720 two-direction training comparisons. Random deletion included 110 of the 450 related pairs. Calibration had two directed related pairs and was unchanged. Extra evaluation products were all singleton families.

| Backbone | Related hardest /480 | Random removed hardest /480 | All correct | Random correct | Family excluded correct | Family excluded unfamiliar | Family excluded false pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen |34|32|41023|41037|40983|2113|39930|
| Closed |36|34|37645|37434|37575|1438|89980|
| Float |38|28|41687|41535|41843|2645|173492|
| Sign |31|27|39795|39651|39700|2307|242022|

Rolling denominators are 68112 known, 251432 unfamiliar and 6961856 nonmate pairs. Excluding relatives changed correct accepts by at most 156 (0.23 percentage points) compared with all negatives. Frozen DINO slope decreased from 2.613 to 2.586. The frozen first galleries had 481/704 correct, 21/2392 unfamiliar accepts and 373/67408 false pairs. No arm qualifies. Removing related nonmates from the verifier loss does not reproduce the large changes from [switching verifier products](separate_head.md). This does not test family weighting of positives or changing neural training. Single random mask and repeated galleries limit inference.
