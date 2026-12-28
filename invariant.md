# Learning rotation stability from twelve views

Two agents reviewed the physical development protocol. [Discriminative whitening](https://arxiv.org/abs/1711.02512) and [XQDA](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Liao_Person_Re-Identification_by_2015_CVPR_paper.html) motivate comparing within-identity and between-identity variation. Adaptations only.

Keep [block 12 mean](words.md), including its 96 patch bits. Reproduce the original head, then refit the same control and three learned variants with identical four-way cross-fitting. Split 128 fitting IDs in order into four groups of 32. Each group supplies only internal original-angle pairs (up to 31 wrong partners per query versus 127 before). Learn its maps on the other 96. Normalize genuine and negative mass equally per usable identity as before, combine groups with equal total weight, retain logistic mass 24. Relearn maps on 128 before applying unchanged to the separate calibration and test panels. Same gates, missing cases and both directions. No reserve access.

Per neural backbone use all valid fitting frames from the 0, 30 and 60 start quartets. Apply existing setup nuisance and role centering then L2 normalize. Each identity has equal mass spread over usable frames. W is mean population covariance about each identity mean, B population covariance of identity means. Compare inverse square root of W, inverse square root of W+B, and the top 64 generalized directions of B versus regularized W. Add trace divided by dimension times identity to each denominator, eigenvalue floor 1e-10. Require at least 64 positive directions above one billionth of the maximum. Use the symmetric square root of the retained metric for a consistent orientation under sign flips. Fit in float64, deploy float32. Transform centered vectors before normalization, pooling and original Gaussian signs. Recompute both reliability bytes. Extra training views never enter an evaluation record. Report cross-fit and final map statistics, score drift and both error budgets. Risk includes amplified noise, oversampled directions and limited diversity of training negatives.

## Results on reused physical objects

Run [invariant.py](invariant.py) after [angle fit](angle_fit.md) and [patch extraction](words.md). [Counts by panel and direction](invariant.csv), [maps](invariant-maps.csv), [score drift](invariant-drift.csv). Original control counts and patch codes reproduced. The regularized between-object problem had rank 95 during cross-fitting and 127 on the full training fold. Each pair of dense float32 maps adds 4718592 shared bytes, outside the 64 bytes per enrollment.

| Map | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | First rank /18480 |
|---|---:|---:|---:|---:|---:|---:|
| Original |101|6|13264|830|5236|17965|
| Matched |99|6|13197|777|5104|17956|
| Within |101|11|13331|988|4818|17958|
| Total |100|14|13352|1065|5412|17830|
| Discriminant |98|9|13463|855|4774|17966|

Discriminant gained 266 correct trials over matched with 78 additional unfamiliar accepts. It reached 72.85% correct, 0.863% unfamiliar and 0.186% pair errors across shifts. Both pooled directions were below 1% unfamiliar (392 and 463 of 49560). Panel 2 exceeded the budget with 349/33040, and the first galleries exceeded it with 9/708. On panel 1 the mean genuine score declined from 4.03 during calibration to 3.47 on evaluation. The raw floor alone rejected 1740 correct leaders there. Gallery shifts reuse the same 420 development identities.

## Follow-up on view count and branch contributions

Two reviewers approved a matched comparison using the same discriminant procedure. Repeat matched and discriminant. Compare learning both 64-axis maps with four original training views, mapping only DINO or only SigLIP at 64 axes with all twelve training views, and mapping both at 32 or 88 axes with all twelve. Keep the original-angle head fitting, references, patch bits, Gaussian projections, reliability procedure, calibration and evaluation unchanged. Require sufficient numerical rank on every fit. Report eigenvalue gaps and sign redundancy. The 88-axis fit may include unstable directions near the training rank limit, while 32 may lose useful distinctions.

### View and branch results

Run invariant.py --axes after the original run. [Panel counts](invariant-axes.csv), [maps](invariant-axes-maps.csv), [score drift](invariant-axes-drift.csv), [sign diagnostics](invariant-axes-bits.csv). Matched and discriminant counts reproduced, unmapped branches and patch codes retained exact parity. The map diagnostics now include the selected boundary eigenvalue and its gap to the next eigenvalue.

| Learned branches and training views | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|
| Matched control |99|6|13197|777|5104|
| Both 64, twelve |98|9|13463|855|4774|
| Both 64, four |103|9|13404|824|3806|
| DINO 64, twelve |93|5|12977|726|4642|
| SigLIP 64, twelve |104|13|13481|1013|5368|
| Both 32, twelve |96|4|12909|700|5016|
| Both 88, twelve |100|11|13252|929|4950|

Four training views gave up 59 hits relative to twelve while reducing unfamiliar accepts by 31 and wrong pairs by 968. All three rolling panels had fewer than 331 unfamiliar accepts of 33040 (302, 210 and 312) and fewer than 8563 false pairs of 856240 (2464, 638 and 704). The first galleries alone still exceeded the unfamiliar budget. SigLIP-only adaptation produced the most pooled hits but exceeded that budget by 22.

All maps had sufficient rank. The smallest observed boundary eigenvalue gaps at 32, 64 and 88 axes were 0.0570, 0.0148 and 0.00278. Sign covariance participation, the squared trace divided by the sum of squared entries, ranged from 39.8 to 53.6 across control branches and panels, falling to 25.1 to 30.3 at 32 axes. This indicates more correlated signs. No result reached the 15708 hits required for 85% across shifts.
