# Predicting the strongest wrong match

[Test score normalization](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-bmt.2013.0066) motivates learning the impostor response. Both reviewers requested a feasibility audit. [Verified](probe_offset.md) that the previous primary arm exceeded the strict unknown budget in fold zero, explaining its higher hit count than feasible hindsight. All feasible points respected the bound.

Repeat probe_offset with neural plus aspect inputs. Replace equal target weights with rival weights .5, .75 and 1 crossed with ridge penalties 1 and .1. Primary .75 with 1. Keep all calibration and decisions unchanged in procedure. Check midpoint control, raw and unknown budgets per fold and exact hindsight separately. Reviewers warn that a single strongest rival is noisy, especially for weak ridge. Same 64 bytes, measured +/-90 degrees, >=85% recognition and <1% both errors. Development only.

## Outcome

Run probe_offset.py --tail. The midpoint ridge 1 control reproduced. Every feasible operating point respected the exact diagnostic on identical denominators. [Counts](probe-tail.csv), [cutoffs](probe-tail-audit.csv), [regression errors](probe-tail-fit.csv). File labels r and p multiply rival weight by 100 and ridge by 10.

|Rival / ridge|First correct /1408|First unknown /1688|Rolling correct /68112|Unknown folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight correct|
|---|---:|---:|---:|---:|---:|---:|---:|
|.5 / 1|1160|15|55421|548 + 439|3212|54|55328|
|.5 / .1|1185|22|56709|780 + 562|7018|14|55770|
|.75 / 1|1116|16|52059|449 + 544|5500|81|54382|
|.75 / .1|1053|14|49724|510 + 372|6908|0|53827|
|1 / 1|1007|9|46965|441 + 320|5082|17|49789|
|1 / .1|816|0|38287|105 + 128|2904|0|48733|

Primary .75 / 1 lost 3362 correct hits versus midpoint ridge 1 and failed fold 1. Midpoint .1 reached 83.26% but admitted 1342 unfamiliar searches. Even hindsight left a gap of 2126. Neither rival-only arm passed recognition. No promotion. Dependent development results only.
