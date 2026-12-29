# Predicting difficult records as well as difficult queries

[Score normalization](https://www.cse.msu.edu/~rossarun/pubs/RossScoreNormalization_PR05.pdf) and [template bias](template_bias.md) motivate correcting both sides. Both reviewers approved subject to separating training targets from query fitting and avoiding double counting the lead.

Keep probe_gallery cyclic query control. To construct record targets, cross-fit the query regression between the two entire training sources (original 252 vs opposite development half, preserving families and starts). For each held source estimate both query shifts using only the other source with weight 252 and ridge .1. Base encoder and scores stay unchanged and previously used opposite training products. For each training record average its two adjusted genuine scores and take the midpoint with its highest adjusted raw impostor among the other panel products' probes. Use the same probe for secondary. Use pre-gap scores only for both targets. No rival lead is part of this fit. Panel sizes vary, which may bias maxima.

Fit a shared .1 ridge on centered signed bits scaled by sqrt(320) in the denominator, plus valid-band means of four original channels and four absolute step magnitudes, training-standardized then tanh divided by sqrt(8). Equal sources, total 252. Use half (primary) or full predicted deviations on both scores or half on secondary only. Recompute winners and gaps once and apply full-training cyclic query shifts. No retained offsets or added bytes. Report control parity, reversals, false accepts concentrated per record in aggregate and category errors. Same gates, 64 bytes, measured +/-90, >=85% and both errors <1%. No independent validation.

## Findings

Run probe_template.py. All cyclic counts reproduced. [Counts](probe-template.csv), [cutoffs](probe-template-audit.csv), [rank and concentration](probe-template-rank.csv).

|Adjustment|First correct /1408|First unknown /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Query only|1208|19|58224|877 + 750|6666|46|55455|
|Half|1096|11|52761|830 + 316|7414|14|53983|
|Full|894|8|42358|723 + 150|10032|0|49794|
|Half secondary|1140|16|53637|860 + 283|2200|99|55182|

Half changed 15347 leaders across known and unfamiliar searches while preserving the total known top rank count of 67104. It lost 5463 hits. Pillow unfamiliar accepts fell from 946 to 484 while stool errors rose from 204 to 247. Full reduced pooled unfamiliar accepts to 873 but failed fold 0 and recognition. Records attracting at least one unfamiliar accept across record-start combinations fell from 115 to 90 for half, 73 full and 63 half secondary. The largest count stayed 44. Repeated shifts are dependent. Keep query-only as a development comparison. No promotion.
