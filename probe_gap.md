# Does limiting the winner's advantage reduce mistaken acceptance?

The [frozen diagnostic](probe_pairs.md) motivates recalibration. Like [open-set recognition](https://www.mdpi.com/2079-9292/14/20/3983), the question is whether to accept a candidate at all. Two reviewers approved. Compare half the primary gap, one quarter, none, half the gap clipped at 4 or 8 before halving, and .5g/(1+abs(g)/8) (primary). Use odd extensions throughout including signed genuine leads. Retain unique primary winner, raw scores and rank. Recompute cyclic confidence targets and fit query corrections per arm, then repeat joint calibration and strict hindsight audit. Report cutoff movement and paired changes by gap below 4, 4 to below 8 and at least 8. Expect clipping to preserve more genuine matches than dropping the gap but recalibration could offset any benefit. Same 64 bytes, measured +/-90, 85% correct accepted and <1% both errors. Exploratory development only.

## Results

Run probe_gap.py. Original rows and raw scores reproduced. [Counts](probe-gap.csv), [cutoffs](probe-gap-audit.csv), [paired changes](probe-gap-paired.csv).

|Bonus|First correct /1408|First unfamiliar /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight correct|
|---|---:|---:|---:|---:|---:|---:|---:|
|Half|1208|19|58224|877 + 750|6666|46|55455|
|Quarter|1198|20|57092|845 + 612|6666|87|55235|
|None|1122|12|52409|723 + 243|2728|117|54480|
|Cap 4|1139|16|53517|848 + 281|2200|95|54962|
|Cap 8|1183|18|56623|847 + 625|7194|14|55060|
|Soft|1162|16|55186|815 + 447|6666|87|55021|

The primary soft rule prevented 490 unfamiliar accepts and added 125. It recovered 247 hits but lost 3285. Gaps of at least eight accounted for 205 prevented errors and 918 lost hits. Joint calibration changed raw thresholds from -.590/.156 to -.590/.168. Removing the bonus also changed those thresholds to .921/1.935, explaining part of the reduction in raw errors. Even under retrospective cutoffs all five changes fell short of the original. Keep the half-gap rule as development comparison. No independent inference from repeated galleries.
