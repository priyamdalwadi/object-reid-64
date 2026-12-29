# Fusing patch statistics before discriminant fitting

Two reviews approved seven ALOI development arms. The [DINOv2 model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) describes class and patch outputs. Instead of [separate bit allocations](dual.md), test early addition on the [asinh 25% maximum](score_mix.md) matcher. Freeze ID30, PP16, folds, both corrections, all non-DINO inputs, gate fitting recipe and 64-byte layout. No validation access.

Compare original CLS to unit(CLS + r local) for r=0.5 or 1 with foreground block 6 mean, block 12 mean or block 12 population SD from [layers](layers.md). Use unit operands separately in all native and warped inputs before fitting, sharing no fitted map across arms. Retain exact CLS for existing missing token fallbacks or near cancellation below 1e-8. Refit projections, scaling, heads and gates. Block 6 and SD may be misaligned. Check ID order, input alignment, fallback rates, fixed non-DINO record fields, control counts, paired changes, both errors and all panels. No additional inference passes over the maximum query method, but patch handling has a cost.

## Results

[Runner](early_mix.py), [counts](early-mix.csv), [input checks](early-mix-input.csv). The paused run was restarted from scratch. Original counts and gates matched exactly and fixed record fields passed. Mean cosine to CLS was 0.007 for block 6 mean, 0.622 for block 12 mean and -0.012 for block 12 SD. Each arm had 20 fallbacks among 5040 inputs and no near cancellations.

| Local cue and weight | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | Wrong known |
|---|---:|---:|---:|---:|---:|---:|
| Original |114|7|15722|894|9702|15|
| Mean 6 half |114|9|15767|862|10032|0|
| Mean 6 full |115|9|15814|957|11946|0|
| Mean 12 half |112|8|15598|863|9394|15|
| Mean 12 full |112|7|15678|673|10032|0|
| SD 12 half |113|6|15589|797|10516|15|
| SD 12 full |116|8|15701|826|10054|15|

Block 6 half gained 149 hits and lost 104. Large width-change hits rose from 1254 to 1342. It increased pair errors and failed first-gallery rejection. Both block 6 weights lost recognition on panel 0. Full block 12 mean eliminated wrong known accepts and reduced unfamiliar accepts most but fell 30 hits short across shifts. No local addition passed both pooled checks. Repeated exposures are correlated. No new independent result.
