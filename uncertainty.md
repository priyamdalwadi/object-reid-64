# Can enrollment disagreement predict side-view uncertainty?

[Probabilistic Face Embeddings](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shi_Probabilistic_Face_Embeddings_ICCV_2019_paper.pdf) and [QMagFace](https://openaccess.thecvf.com/content/WACV2023/papers/Terhorst_QMagFace_Simple_and_Accurate_Quality-Aware_Face_Recognition_WACV_2023_paper.pdf) motivate representing uncertainty and adjusting similarity. We test simple opposing-view statistics on catalog objects. The earlier [two-object experiment](pairs90.md) found that adding different stability cues hurt on ALOI. Opposite views may agree even when side views differ.

Two reviewers approved a retrospective experiment. Reuse the [color baseline](signed.md), original training galleries and nested gates via hue.py, every correlated shift, all categories. Freeze 20+12 neural prefix bytes, 16 original quantile bytes, 8 signed color bytes and 8 padding or uncertainty bytes. Compact color into bytes 48-55. For each centered neural branch store front/back cosine as 128 + round(127 cosine). For lightness, chroma, Laplacian, gradient, a and b store mean absolute difference of the four front/back codes as 1 + round(distance). Clamp codes to 1..255. Reserve zero for missing, assert complete coverage on this corpus. Decode exclusively from serialized enrollment. No side query at enrollment.

Compare padded baseline, eight additional features (cosines and log1p distances), those plus eight elementwise interactions with corresponding original comparison features, and compensation alone. For compensation divide each neural agreement by max(0.5,sqrt((1+cosine)/2)), clip to [-1,1]. Subtract half the matching stored discrepancy from each raw profile distance, floor at zero before log1p. Compensation may amplify false matches. Use identical fold-only standardization and training mass. Verify prior control counts. Report panel and overall results plus descriptive disagreement quartiles within panel by increasing one minus average decoded cosine, stable index tiebreak. Group known by truth and unfamiliar probes by winning candidate. Quartile labels never enter decisions. No new validation data.

[Script](uncertainty.py), [summary](uncertainty-summary.csv), [individual shifts](uncertainty-shifts.csv), [quartile counts](uncertainty-strata.csv). Run uncertainty.py after signed_extract.py from CameraLab. All 1047 control shifts reproduced.

| Mode | Original correct /440 | Original unfamiliar /827 | All correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Passing shifts /1047 |
|---|---:|---:|---:|---:|---:|---:|
| Control |337|9|33600|705|7246|190|
| Spread |330|11|32655|528|7489|224|
| Interaction |320|11|32121|567|8259|212|
| Compensation |349|9|34572|639|10724|273|

Compensation gained 972 correct trials but lost 494 first ranks. For the least variable enrollment quartile it reduced hits from 9314 to 8760 out of 11748. For the most variable it raised hits from 6807 to 8062 out of 11308. Unfamiliar accepts with a winner in that last quartile rose from 142/22789 to 168/29931. Denominators change as winners change. Pillow errors account for 7490 of the 10724 passing wrong pairs. Pillow rank dropped from 5180 to 4679 out of 5324. All results are correlated development data. No arm met the criteria.

## Factor comparison

Two agents reviewed this retrospective follow-up. For the same record and same eight comparison channels, cross neural divisor 1, sqrt(r), r for r = max(0.5,sqrt((1+cosine)/2)) with profile subtraction 0, 0.25 or 0.5 times the corresponding stored mean discrepancy. Clip as above. Refit under the same fold and gate rule. Require both corners to reproduce every count. Report all nine, worst category, rank, ties, errors and paired changes per panel. Count saturated neural and zero profile terms across distinct directed probe-candidate comparisons, separately for mates and nonmates. No category-specific choices. Expect partial compensation to reduce some ranking failures.

[Run factors.py](factors.py) after uncertainty.py. [Paired panel changes](factor-summary.csv), [worst categories and macro rates](factor-worst.csv), [saturation](factor-saturation.csv). Both corner feature matrices and all prior shift counts reproduced. N indexes the three divisors in order. P indexes the three fractions in order.

| Mode | Original correct /440 | Original unfamiliar /827 | All correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Rank /46068 |
|---|---:|---:|---:|---:|---:|---:|
| N0P0 |337|9|33600|705|7246|45650|
| N0P1 |331|9|32323|624|8254|45468|
| N0P2 |336|10|33171|556|11597|45270|
| N1P0 |347|9|34507|707|7411|45666|
| N1P1 |342|9|33416|613|8216|45460|
| N1P2 |345|10|34285|615|10816|45247|
| N2P0 |350|9|34641|676|7174|45651|
| N2P1 |349|9|34032|614|8112|45428|
| N2P2 |349|9|34572|639|10724|45156|

Neural-only compensation N2P0 gained 1041 correct and removed 29 unfamiliar and 72 wrong pair errors over control. It reached 75.20% pooled but only 26.33% on pillows. Stool unfamiliar accepts were 4.05%, and the equal-category unfamiliar average was 1.31%. The original galleries had 350 correct and nine unfamiliar accepts, short of 374 and at most eight. The six profile spread bytes can be discarded for this rule, leaving six spare bytes. No independent conclusion.

On pillows, full profile compensation increased zero-valued wrong comparison terms from 0.19% to 13.05%, consistent with losing discriminative detail. No neural comparison saturated there. N2P0 retained 5175/5324 first ranks vs 4679 with N2P2. All settings were evaluated globally.
