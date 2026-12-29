# Averaging two regularization settings

[Weight averaging](https://proceedings.mlr.press/v162/wortsman22a) motivates a single linear verifier combining the two margin heads of [verifier_ridge](verifier_ridge.md). Both reviewers approved. Weights on half penalty 0, .25, .5 (primary), .75 and 1, remaining weight on unit penalty. Average unrounded slopes and verify equivalent final score averages including the shared offset once. Reproduce endpoints, recalibrate two-ID gates per setting. Same first and rolling 22-product galleries, 387 development products, +/-90, 64 bytes.

Screen as previously registered: >=85% correct accepted and <1% each unfamiliar and raw errors for both pooled first and rolling. Prefer lowest worst rolling fold unfamiliar rate, highest minimum rolling fold recognition, then weight order .5, .25, .75, 0, 1. None if all fail. Development only. Separately inventory unused product families by metadata without scoring. Any independent trial requires separate review and frozen membership, fold assignment, cutoffs and exclusions.

## Results

[Counts](margin-blend.csv), [threshold audit](margin-blend-audit.csv), [paired changes](margin-blend-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_add_id2|1200 / 15|58190|924|2838|63|58967|
|mix0.25|1200 / 15|58179|902|2838|63|58998|
|mix0.5|1195 / 15|58157|891|2838|63|59014|
|mix0.75|1195 / 15|58114|886|2838|57|59020|
|margin_add_id2_x0.5|1192 / 15|58063|885|2838|57|59055|

Run margin_blend.py from CameraLab. Both endpoints reproduced. Primary .5 missed first recognition by two. Only mix0.25 passes both pooled checks. Fold 0 misses first recognition and unfamiliar rejection and rolling recognition (28903/34320). Fold 1 rolling gives 29276/33792. The two thresholds from the calibration rows of the audit are frozen for an independent trial. The overlapping first and rotating checks are development results only.
