# Query-only aspect sensitivity

Two reviewers approved this ALOI development test. [Test-time aggregation](https://arxiv.org/abs/2011.11156) and the [earlier warp experiment](warp.md) motivate testing score stability across aspect changes. Freeze PP16 native, majority, extra endpoints, [int8 cross-bank top one](compact_bank.md), candidate max, quarter weights, first 24 and half-gap gates. Keep all enrollment, gallery and reference bytes unchanged.

Use the three [cached inputs](warp_extract.py) at native width, half and double from a single real query, with identical setup centering and map. Keep native scores, appearance and geometry. Compare no addition with appending two features, one per neural branch, using either mean, max, min or range over the three compensated clipped similarities for that candidate. Apply throughout held training, setup-side corrections, all four reference folds and calibration and evaluation. Fail on nonfinite data, retain original availability, fit ID30 and thresholds per rule. No reserve.

Check native counts, saturation, paired changes, aspect-change strata, directions, rank switches and false matches. Maximum can reward impostors and minimum can reject narrow sides. Extra passes cannot expose occluded surfaces. The experiment uses cached features and needs two extra network passes per incoming image in operation.

## Results

Run [query_warp.py](query_warp.py) after compact bank with the native and warp caches. [Panel counts](query-warp.csv), [saturation](query-warp-quality.csv). Original counts, setup and evaluation query projections, head and eligibility checks passed. All variants used the same gallery records. Of 116206 valid comparisons per branch and width at most two saturated. The large column counts usable exposures where width changed by a factor of two or more.

| Added statistic | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known | Large /2420 |
|---|---:|---:|---:|---:|---:|---:|---:|
| None |114|9|15694|944|9812|15|1243|
| Mean |111|5|15384|630|9460|0|1172|
| Maximum |113|6|15494|657|9570|0|1202|
| Minimum |112|5|15303|650|9064|0|1165|
| Range |115|11|15634|1034|9680|15|1169|

Maximum gained 39 and lost 239 hits versus native. It improved correct first ranks from 18133 to 18158 and had zero wrong known accepts. Unfamiliar counts of 252, 86 and 319 per 33040 met every panel limit, with the first galleries also passing. However rolling recognition missed by 214. None improved recognition on large width changes. Even the maximum had only 4557 hits of 6160 on panel 1, the group with many large aspect changes. Extra query robustness here mainly improved rejection.

These cached comparisons require three neural passes per query and three sets of reference comparisons, without additional per-object enrollment storage. Each additional pair of 768-D float32 query features occupies 6144 bytes if materialized, excluding model workspaces. No live timing or independent validation. The earlier warp study measured extraction cost separately.
