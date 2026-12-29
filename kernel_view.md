# Nonlinear features from training landmarks

[Kernel discriminant analysis](https://www.sciencedirect.com/science/article/pii/S0031320319302201) motivates a nonlinear map before the metric fit. Two reviewers approved. Both predict smoother radial similarities transfer better to oblique images. The training landmarks represent the target categories, so distribution shift on the original calibration panels could dominate.

Per fold use 768 distinct cardinal views from the opposite development half, all four for 192 training products or three per ID plus fourths in panel order up to 768 for 195 products. Cycle the omitted angle across IDs to balance angles. All views of an identity stay in one role. For each branch use unit vectors after original training centering. Compare unchanged centroid, regularized linear kernel and exp((cosine-1)/tau) at tau 1 (primary) and .25. Multiply kernel rows by symmetric inverse square root of landmark Gram plus .01 identity. Fit means on mapped original 240 training products only. Linear is a subspace control. Refit dual_gate moments, both projections, centroid bank, heads and calibration. Same 64 bytes, 387 development products, first and rolling, measured +/-90, >=85% and both errors <1%. Report conditioning, landmark coverage, held-view similarity, costs and separate hindsight. No independent validation.

## Results

All 64 control rows reproduced. [Counts](kernel-view.csv), [cutoffs](kernel-view-audit.csv), [coverage](kernel-view-coverage.csv), [fit](kernel-view-fit.csv), [similarities](kernel-view-scores.csv).

|Method|First correct /1408|First unknown /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight correct|
|---|---:|---:|---:|---:|---:|---:|---:|
|Unchanged|1084|11|51139|367 + 426|4290|31|52404|
|Linear|1142|20|53715|755 + 528|7920|20|52111|
|Smooth|1149|21|54335|746 + 645|11044|37|51802|
|Local|1115|20|52659|698 + 674|8558|43|49934|

Smooth gained 3196 hits including 2340 pillows. Its 1391 unfamiliar accepts exceeded the combined fold allowance of 916. Every landmark method failed each fold on unfamiliar probes. Even hindsight under strict per-fold budgets failed to improve the original ceiling. These searches repeat identities and are development only.

Every branch had 768 distinct reference vectors, 192 per angle. Smooth mean panel-best similarities averaged .840 DINO and .800 SigLIP. Regularized condition numbers spanned 3137 to 34306. Smooth Gram effective ranks were 4.66-4.81. Two float64 landmark matrices and two inverse roots require 18874368 additional shared bytes plus original means. Direct application costs 2359296 multiply-accumulates per image plus normalization and 1536 exponentials for radial kernels. No edge timing. Keep the unchanged representation.
