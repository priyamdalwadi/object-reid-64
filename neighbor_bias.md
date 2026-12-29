# Can neighboring records predict the confidence cutoff?

Two agents reviewed this development test. [Local scaling](https://www.jmlr.org/papers/v13/schnitzer12a.html) motivates detecting records similar to many others. Adapt [density](density.md) to catalog products with learned confidence adjustment only. Keep [template bias](template_bias.md) training, calibration, evaluation roles, angles, galleries, weighting, 1441 raw cap and metrics unchanged. Compare scalar control, adding two density values, then adding the same neural signs alongside density.

Compute a symmetric proxy using signed dot products divided by each branch bit count and identical Lab comparisons, scored with the frozen smooth weights. For each winner use the maximum and mean of its four highest proxy scores among the other 21 current records. Exclude self, check symmetry, require valid neighbors. Standardize on the 252 training products' winning searches only. Report within-record cutoff variation across gallery memberships. No stored adjustment. Expect modest gains if common lookalikes cause false accepts, with possible genuine rejection in dense groups. Same >=85% and both <1% targets, 64 bytes. No independent claims.

## Results

[Implementation](neighbor_bias.py), [counts](neighbor-bias.csv), [cutoff spread](neighbor-bias-spread.csv), [hindsight comparison](neighbor-bias-budget.csv). Control rows matched template bias exactly. All arms passed symmetry, neighbor, decision, ranking and raw parity checks. Raw false pairs stayed at 379/67408 first and 46156/6961856 rolling.

|Confidence|First correct /704|First unfamiliar /2392|Rolling correct /68112|Rolling unfamiliar /251432|Wrong known|Retrospective correct at <1% unfamiliar|
|---|---:|---:|---:|---:|---:|---:|
|Global|475|17|39032|1600|0|42408|
|Density|453|13|36593|1229|4|43225|
|Density and signs|470|19|39226|1489|11|43759|

Mean within-record cutoff SD across panels and starts was 0, 0.242 and 0.264 respectively. The combined model gained 1577 correct rolling decisions and lost 1383. It reduced unfamiliar accepts by 111 but introduced 11 wrong known matches and lost five first-gallery hits. Even choosing the confidence threshold with evaluation labels under the fixed raw gate gave only 64.25% for the combined rule. Reject these replacements. Gallery shifts reuse images and products. No independent validation.
