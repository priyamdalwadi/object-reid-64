# Should unstable color and edge fields count less?

Two reviewers approved this development study. [Probabilistic embeddings](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shi_Probabilistic_Face_Embeddings_ICCV_2019_paper.pdf) motivate considering uncertainty together with distance. Here opposing-view differences are heuristic scales, without a Gaussian assumption. Both reviewers expect unpenalized scaling to attract asymmetric impostors.

Freeze [segment replacement](segment.md) records, selection of alpha, matched bands, two training folds, scorer refits, calibration, first and rolling comparisons and [hindsight diagnostics](mask_energy.md). Use the decoded absolute half-difference s in original code units per band and field. Replace log(1+absolute residual) by log(1+absolute residual/(1+s)) after selecting the mixture. Recompute the same mean and two order statistics. Check exact equality where s is zero. Compare original replacement, scaled alone, scaled with four matched mean log(1+s) inputs and original replacement with both four mean distance reductions and four mean log scales.

Repeat the [fixed disagreement split](mixture.md) at mean s >=2 across all 16 fields including zeros. Group known probes by true enrollment. Group absent probes separately by baseline and current winners. Report category, rank, eligibility, winner switches, accepted errors and paired changes. A change of leading ID changes the current-winner groups. Require >=85% correct accepted at measured +/-90 degrees, both errors <1%, 64 bytes. No independent validation.

## Findings

[Implementation](hetero.py), [results](hetero.csv), [stratified counts](hetero-strata.csv) and [retrospective budgets](hetero-budget.csv). Original counts reproduced. Zero-scale and matched-support checks passed. In the strata file hits for absent groups are false accepts. The same absent trials are tabulated two ways.

|Arm|First correct /1408|First unknown /1688|First pairs /66704|Rolling correct /68112|Rank one|Eligible|Unknown /91672|False pairs /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Replace|914|11|415|41878|66857|61182|545|17908|0|47205|
|Scaled|1025|16|1420|48498|65566|63264|1058|71324|0|47338|
|Scaled and log scales|464|18|2926|21253|61259|59022|829|148434|78|21093|
|Original plus reductions and scales|413|26|2767|19707|61584|59166|1011|140844|114|18529|

|Original correct by category|Low disagreement|High disagreement|
|---|---:|---:|
|Fixtures|14087/17160|2082/4312|
|Pillows|3863/11440|866/9856|
|Planters|10932/12672|375/880|
|Stools|9414/11308|259/484|

The original gap appears within each category. Scaling gained 5491 and lost 48 hits on high disagreement and gained 2424 and lost 1247 on low. But 27911 unfamiliar leaders changed and high-disagreement winners rose from 27127 to 40317. Unfamiliar accepts against these winners rose from 103 to 502. The unrestricted learned scale inputs made this worse. For the scaled arm, first unfamiliar errors were 12/856 and 4/832. The apparent gain shrank to 133 hits at retrospective matched budgets. Reject direct scaling. No independent test.
