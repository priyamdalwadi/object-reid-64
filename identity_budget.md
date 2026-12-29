# Joint calibration by affected object

Extend [identity_gate](identity_gate.md) to the two-dimensional threshold search. Both reviewers approved. Freeze [aspect_byte](aspect_byte.md) margin_add and rank_add. Compare four-start 17-event calibration with allowing 1, 2 (primary margin) or 3 (exploratory, above 1%) distinct unfamiliar calibration spins of 240 to pass both gates. Count each source once over all shifts and angles. Same cap 8236/1647360 raw. Maximize correct accepts then minimize unfamiliar events, then raw passes, then prefer higher thresholds. Process ties together. Report actual event counts, spin counts, worst recurrence and paired outcomes. One spin can dominate the rate.

The evaluation criteria still use searches. Same 387 development products, first and rotating 22-entry galleries at +/-90, >=85% correct and both errors below 1%, 64 bytes. No independent test.

## Results

[Counts](identity-budget.csv), [threshold audit](identity-budget-audit.csv), [paired changes](identity-budget-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_add|1203 / 15|58019|999|2574|63|58967|
|margin_add_id1|1136 / 12|55567|713|2046|57|58967|
|margin_add_id2|1200 / 15|58190|924|2838|63|58967|
|margin_add_id3|1208 / 17|58060|1242|2574|97|58967|
|rank_add|1199 / 14|57957|939|2574|62|59132|
|rank_add_id1|1131 / 12|55316|689|2046|57|59132|
|rank_add_id2|1207 / 15|59024|1137|4114|79|59132|
|rank_add_id3|1208 / 20|58059|1273|2574|97|59132|

Run identity_budget.py after aspect_byte. Both controls reproduced. Primary margin_add_id2 improved correct accepts by 171 and prevented 75 net unfamiliar accepts. Pooled first passes (1200/1408, 15/1688, 69/66704) but rolling has 924/91672, eight over the limit. Fold 0 has 28913/34320 and 471/46632, fold 1 has 29277/33792 and 453/45040. Both miss the unfamiliar target. Affected evaluation spins were 16 and 14 with worst shares 96/471 and 80/453. Calibration affected 2/240 per fold and produced 19 and 10 events. Hindsight unchanged as expected. No independent validation.
