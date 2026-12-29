# Regularization and grouped calibration

[Regularization under group shifts](https://arxiv.org/abs/1911.08731) motivates checking whether a smaller logistic verifier norm helps transfer. Both reviewers approved. Reproduce [identity_budget](identity_budget.md) margin_add_id2 and rank_add_id2. Keep all features, standardization, 64-byte records, upstream scores and sample weights unchanged. Multiply final verifier L2 penalty by 2 (primary margin), 4 or .5 with free intercept, implemented by dividing all loss weights by that constant. Refit two-ID gates. Report affected spins, repeated errors and fold outcomes.

Require >=85% correct, <1% unfamiliar accepts and <1% raw nonmate passes on both pooled first and rolling 22-product galleries at +/-90 on 387 development products. Among qualifiers prefer lowest worst rolling fold unfamiliar rate, highest minimum rolling fold recognition, then primary order margin before rank and multipliers 2,4,.5,1. Select none if all fail. This screening does not demonstrate generalization or independent validation.

## Results

[Counts](verifier-ridge.csv), [threshold audit](verifier-ridge-audit.csv), [paired changes](verifier-ridge-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_add_id2|1200 / 15|58190|924|2838|63|58967|
|margin_add_id2_x0.5|1192 / 15|58063|885|2838|57|59055|
|margin_add_id2_x2|1192 / 16|57819|928|2662|63|58786|
|margin_add_id2_x4|1194 / 16|57704|931|2662|63|58218|
|rank_add_id2|1207 / 15|59024|1137|4114|79|59132|
|rank_add_id2_x0.5|1179 / 13|57229|842|2288|74|59217|
|rank_add_id2_x2|1180 / 14|57279|845|2288|57|58975|
|rank_add_id2_x4|1182 / 14|57293|847|2288|58|58407|

Run verifier_ridge.py after identity_budget. [Training diagnostics](verifier-ridge-fit.csv). Both controls reproduced. The initial diagnostics export failed due to mismatched column names. Repeating after the export fix produced byte-identical counts and gate audits. The primary margin x2 fails first and rolling recognition and rolling unfamiliar rejection. No setting qualifies.

Exploratory margin x0.5 passes rolling in aggregate (58063/68112, 885/91672, 2838/3447136) but falls five short of 1197/1408 required first. Fold 0 rolling recognition also misses (28835/34320). The 885 events affected 31 source spins (17 and 14 per fold, maxima 96 and 80). Stools still gave 272/6168 false accepts and pillow recognition was 15066/21296. First and rolling overlap. No new independent evaluation.
