# Give each source object its own hard examples

Two reviewers approved this development experiment. [Tilted empirical risk](https://arxiv.org/abs/2007.01162) and [batch hard learning](https://arxiv.org/abs/1703.07737) motivate emphasizing a source's worst views. Here smooth signed verifier logits before applying logistic loss. The [previous 2% mining](survivor.md) kept as few as two source identities in a panel.

Repeat both all-negative controls from survivor, assisted full 64 bytes and 1441/411840 raw pair budget. Reuse all cross-fitted training searches. Within each training panel group by source ID and class, positive for correct unique known, negative otherwise. Take logit for negatives and its negative for positives. Replace the signed logits in each group with temperature times log of mean exponential of signed logit divided by temperature, then apply softplus with group weight equal to original row count divided by 320. Apply to negative groups only (ordinary positive loss), or both. Test temperatures 1 and 0.25 and both 2 and 17 inputs. Keep half squared L2 excluding bias. No change to standardization, ranking, raw filter, or confidence calibration above all unfamiliar calibration winners.

Verify finite differences, singleton reduction, coverage, softmax concentration by source, angle and winner. Both reviewers predict negative-only at temperature 1 transfers better. Strong emphasis can amplify near duplicates. Compare first and rolling outcomes and the same retrospective strict <1% unfamiliar budget diagnostic. Require >=85% accepted correct at +/-90 degrees and <1% each unfamiliar accepts and raw pair passes. No independent data.

## Outcome

Control decisions replicated. Both classes covered all 240 sources. Maximum finite difference discrepancy was 2.74e-8 or less and maximum fitted gradient below 1.13e-6. Median effective negative observations per source ranged from 71 to 91 at temperature 1 and 18 to 25 at 0.25. With 17 inputs and negative-only 0.25, a single rival took 91% of within-source negative softmax weight on average and one start took 73%. This measures pooling weights before applying the group loss.

|Inputs / emphasis|Original correct /11088|Extra correct /68112|Extra absent /251432|Extra diagnostic hits|
|---|---:|---:|---:|---:|
|2 control|9513|40112|2050|41825|
|2 negative 1|9334|39236|1677|42276|
|2 negative 0.25|9128|38177|1486|42787|
|2 both 1|9295|39158|1658|42321|
|2 both 0.25|8803|36667|1331|43646|
|17 control|8729|36994|1362|43257|
|17 negative 1|8509|36084|1306|43207|
|17 negative 0.25|8223|35453|1280|43838|
|17 both 1|8527|36030|1316|42813|
|17 both 0.25|7867|34875|1261|43250|

Every new variant reduced both unfamiliar accepts and genuine hits on extra rolling searches. All had zero wrong known accepts and unchanged raw passes (1870/454608 original, 46156/6961856 extra). The strongest new calibrated recognition result had 474/704 hits and 21/2392 absent accepts in the first extra galleries. Even the largest retrospective hit count reached only 64.36%. Reweighting within each source did not solve verification. No promotion.

Run [source_tilt.py](source_tilt.py) from CameraLab after survivor. [All results](source-tilt.csv), [group concentration](source-tilt-mining.csv), [retrospective budget](source-tilt-budget.csv). Repeated galleries are dependent.
