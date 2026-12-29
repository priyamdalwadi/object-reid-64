# Can twelve separate products correct a category offset?

Both agents reviewed this development diagnostic. [Score calibration under domain mismatch](https://www.vut.cz/www_base/vav_priloha.php?prilohaID=279314&vavID=146391) motivates estimating a category shift. We use labeled setup examples. The [prediction audit](expected_view.md) found a large bias on pillows. Correcting genuine scores could also raise the impostor tail.

Freeze base, padded, full agreement and full joint models and thresholds. Use the [existing reference products](richer_training.md), 12 per extra category in separate metadata families. For each record use the mean of both perpendicular genuine logits after any stored adjustment, minus the training genuine mean for that model. Average over starts 0 and 90 and then the twelve products. For every evaluation start subtract zero, half or all of that single category residual from all pair scores. Use the gallery category at setup only. No query-based selection. Retain numeric gates and verify identical ranking, gap and tie decisions. One shared float64 offset per category and model. No extra record bytes.

Verify original gallery counts, reference roles, hashes and family separation. Report variation across reference products, first and rolling results by category and angle and separate cardinal and oblique totals. All 387 products are previously studied development objects. Require 85% accepted at labeled +/-90 degrees and below 1% each for false pairs and unfamiliar accepts. No new validation or exclusions.

## Results

[Run reference_bias.py](reference_bias.py) in CameraLab after expected_view. [Decisions by start](reference-bias.csv) and [reference residuals](reference-offset.csv). All four unmodified results reproduced. The 48 setup products passed the role, family and image checks. Rankings, tie rejection and top gaps were invariant. For each deployed variant the four shared offsets cost 32 bytes total. No setup examples are needed after fitting.

| Model | Strength | Correct /68112 | Unfamiliar /251432 | False pairs /6961856 |
|---|---:|---:|---:|---:|
| Original |0|41023|2102|40106|
| Original |0.5|43434|3307|95018|
| Original |1|46053|11520|270072|
| Padded |0|40737|2050|39974|
| Padded |0.5|43173|3200|94666|
| Padded |1|45637|11188|269192|
| Agreement |0|36778|1249|30360|
| Agreement |0.5|40480|2205|92752|
| Agreement |1|44230|8248|282920|
| Joint |0|34469|643|30492|
| Joint |0.5|37246|1695|88044|
| Joint |1|40721|7300|288904|

The joint reference mean residual for pillows was -5.82 (sample SD 2.80), even more negative than the -4.82 evaluation mean before correction. Full subtraction raised pillow hits from 2533 to 9923 of 21296 but raised unfamiliar accepts from 91 to 6981 of 95832. Pillows accounted for all 181 wrong known accepts. Across categories the full joint correction produced 18999 hits, 3744 unfamiliar and 95986 false pairs for cardinal starts versus 21722, 3556 and 192918 for oblique starts (each out of 34056, 125716 and 3480928). First galleries had 470/704 hits, 80/2392 unfamiliar and 2589/67408 false pairs.

All nonzero variants violated the pooled pair limit. Estimating a genuine mean cannot by itself establish how far lookalikes lie below it. These are dependent development searches. Do not deploy this correction.
