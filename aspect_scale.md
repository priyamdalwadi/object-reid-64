# Learning tolerance for proportion changes

[Input-dependent uncertainty](https://link.springer.com/article/10.1007/s10994-021-05946-3) motivates adapting [aspect_byte](aspect_byte.md) to different views. Both reviewers approved with family-deleted residuals. Freeze margin_add and rank_add. Using only the two centered normalized neural branches of a training probe, regress the difference between the decoded mean opposing log2 aspect and the probe log2 aspect. Fit a second ridge to natural log max(.02, absolute leave-family-out residual), exponentiate and floor at .04. Separately estimate scale relative to fixed zero change. All ridge penalties .1 and equal mass 126 each for original and opposite-half training sources.

Subtract 1 or 2 times max(0, absolute winner residual / scale - 2) from final confidence only (primary learned, margin, 2). Recalibrate each arm on four starts with the usual 17 and 8236 budgets. Risk of large penalties on thin views. Verify both controls and fixed ranking, report penalty frequencies and paired changes by fold, angle, thinness and category. Same 387 development products, first and rolling galleries, measured +/-90, >=85% correct and <1% both errors with 64 bytes per record. No independent validation.

## Results

[Counts](aspect-scale.csv), [threshold audit](aspect-scale-audit.csv), [paired changes](aspect-scale-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_add|1203 / 15|58019|999|2574|63|58967|
|margin_zero1|1195 / 19|57529|1163|2288|103|58322|
|margin_zero2|1195 / 19|57529|1163|2288|103|57905|
|margin_learn1|1196 / 19|57552|1131|2288|103|58592|
|margin_learn2|1195 / 19|57494|1131|2288|103|57671|
|rank_add|1199 / 14|57957|939|2574|62|59132|
|rank_zero1|1195 / 19|57529|1163|2288|103|58302|
|rank_zero2|1195 / 19|57529|1163|2288|103|57947|
|rank_learn1|1196 / 19|57551|1131|2288|103|58557|
|rank_learn2|1195 / 19|57506|1131|2288|103|57650|

Run aspect_scale.py after aspect_byte. Controls reproduced. Primary penalized 64599/159784 searches, lost 525 hits and added 132 unfamiliar accepts. Pillow errors fell from 478 to 391 but planter errors rose from 127 to 324. Stool errors unchanged. Calibration lowered confidence cutoffs from 8.76 and 11.00 to -17.37 and -5.06. Even hindsight totals fell. Reject this change.
