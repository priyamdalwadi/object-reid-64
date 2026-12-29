# Predicting the expected genuine score in one byte

Two reviewers approved. [User-specific score normalization](https://www.cse.msu.edu/~rossarun/pubs/PohRossUserRanking_PR2013.pdf) and [prior disagreement features](uncertainty.md) motivate adjusting the entire match logit. If an enrolled object is view-stable, a merely good score may indicate a lookalike. Conversely, increasing scores for variable objects can inflate false accepts.

Replay [smooth baseline](cue_ablation.md) and a padded variant dropping only the final eight DINO signs, renormalizing projected queries. Fit the usual smooth verifier for each. On 240 fitting identities only, predict each padded record's average true logit on its two perpendicular views. Use linear kernel ridge (sum of squared errors plus coefficient norm squared, intercept unpenalized). First use standardized cosines of centered opposite views in each neural branch. Then append the two unit-normalized means of the corresponding unit vectors. Center inputs over training before solving. Collapse to a primal vector, no retained examples. Labels come from the in-sample verifier and may be biased.

At enrollment compute predicted deviation from the training target mean. Store 128 plus nearest-even rounded deviation times 127 divided by four training population standard deviations, clipped symmetrically to +/-127. Use byte 31, zero-based, reserving 128 as neutral. Compare half and full subtraction of the decoded deviation from every pair logit before ranking and gates. No use of candidate images after serialization. Verify other bytes and zero-weight parity. Recalibrate both thresholds on the same 240 calibration products, preserving 823 allowed pairs and confidence above all unfamiliar leaders.

Compare held prediction errors with the training mean, R-squared, clipping, correlation with maximum nonmate score per candidate, winner changes and recurring false winners. Report 252 original and 387 four-start extra development products only. First and rolling 22-item galleries, >=85% correct accepted at +/-90 degrees, <1% each unfamiliar accepts and false pairs. No holdout.

## Results

Run [expected_view.py](expected_view.py) from CameraLab after band_grad. [Predictions](expected-audit.csv) and [all outcomes](expected-view.csv). Original counts reproduced, other 63 bytes unchanged and unadjusted scores identical to padding. No prediction clipped. Float64 coefficients, deviation intercept and quantization step require 32 shared bytes for agreement alone or 12320 for the joint model. The training target mean is only needed to report absolute predictions. No additional per-object storage.

| Model | Original hits /11088 | Extra hits /68112 | Unfamiliar /251432 | False pairs /6961856 | Leader changes vs padding |
|---|---:|---:|---:|---:|---:|
| Original |9218|41023|2102|40106|n/a|
| Padded |9195|40737|2050|39974|0|
| Agreement half |9100|39014|1702|36784|10994|
| Agreement full |8842|36778|1249|30360|21945|
| Joint half |9069|38323|1274|38918|19958|
| Joint full |8555|34469|643|30492|38881|

Leader changes count all known and absent searches. Full joint adjustment reduced unfamiliar accepts by 1407 versus padding but lost 6268 hits net. Its first extra galleries had 441/704 correct, 16/2392 unfamiliar and 235/67408 false pairs. Seven wrong known accepts in the original vanished even with padding alone.

Joint prediction mean absolute error improved from the training-mean constant's 1.32 to 0.90 on calibration and from 2.96 to 2.73 on extra products. On pillows the mean prediction was 4.95 versus 0.13 observed. Joint absolute error there was 4.95 versus 4.71 for the constant. Averaged across starts, within-pillow correlation with genuine scores was -0.036 versus 0.446 using agreement alone. On stools the joint predictor correlated 0.799 with genuine and 0.353 with strongest wrong scores. These are descriptive correlations across repeated products. Estimating a category offset from separate reference products could address systematic bias, but even a good genuine estimate need not separate impostors. No candidate promoted.
