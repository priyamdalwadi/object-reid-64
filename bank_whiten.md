# Reducing dominant directions in projected features

[Retrieval whitening](https://pmc.ncbi.nlm.nih.gov/articles/PMC7516778/) motivates testing regularized second-moment scaling. Both reviewers approved before scoring. Keep the gate_sweep centroid attention, two enrollments per record, one query, 64 bytes. For each fold and branch independently, use unit projected cardinal rows before bank subtraction from the disjoint opposite half. Compare that bank alone or half its mean outer product plus half that of the original 240 training products. No calibration or evaluation rows. No recentering.

Add mean eigenvalue to all eigenvalues. Apply powers zero (control), -.25 and -.5 with the same symmetric map on both residual roles after .5 subtraction. Normalize again, store signs and query continuously. Both reviewers favor -.25 for noise control, with the blended source as primary. Verify full parity, nonzero norms and report spectrum, mean absolute sign bias and mean absolute Pearson correlation for varying bit pairs. Repeat sign_turn scoring and calibration with hindsight kept separate. Targets >=85% correct accepted at measured +/-90 and <1% raw and unfamiliar errors. Same 387 development products, no independent validation.

## Outcome

All 64 original rows reproduced. Every map passed the nonzero check. [Counts](bank-whiten.csv), [audit](bank-whiten-audit.csv), [spectrum](bank-whiten-spectrum.csv), [bit statistics](bank-whiten-bits.csv).

|Source and exponent|First hits /1408|First unknown /1688|Rolling hits /68112|Unknown folds /46632 and /45040|Pairs /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full|1084|11|51139|367 + 426|4290|31|52404|
|Bank -.25|1036|11|48006|420 + 284|2904|14|50869|
|Bank -.50|1004|9|46823|435 + 197|2376|14|49865|
|Blend -.25|1050|24|48610|607 + 374|3234|28|51229|
|Blend -.50|997|14|45767|424 + 189|2838|34|49855|

Effective rank by inverse concentration ranged from 13.0 to 24.5. The primary blend reduced panel-average sign bias from .403/.333 to .310/.275 and absolute correlation from .173/.157 to .161/.150 for DINO/SigLIP. Yet it lost 2529 genuine hits, including 1590 on pillows, and exceeded the unfamiliar budget in fold zero. Stronger scaling further reduced bias at a cost in recognition. No advantage even with hindsight cutoffs per fold. Retain the original centroid representation. Dependent development searches only.
