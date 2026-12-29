# Learning from wrong winners after query correction

[Hard example mining](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.pdf) motivates weighting high-confidence mistakes. Unlike [survivor](survivor.md) keep all negatives. Both reviewers approved and flagged concentration on repeated identities.

Use [cross_gate](cross_gate.md) group-deleted training offsets, both sources equally weighted, total weight 252, half known and half absent within each query, correctly ranked known as positive. Incorrect known and absent winners are negative. Within each source take the top 5% of negative weight by corrected confidence, include ties. Reassign half the source negative mass to the hard group and half to the remaining negatives, preserving relative weights within each. Compare unchanged training weights. Track source IDs and distinct hard pairs. Underlying training banks and gallery targets still share information.

Freeze [cyclic](probe_gallery.md) raw scores, ranking, 64-byte records and corrected confidence as offset. Fit additive logistic correction with free intercept, half squared L2 norm penalty on slopes, standardized by original weights. Input corrected primary top and raw gap, or also query log aspect and 30 winner comparisons (two sets of 15 with redundant columns). Omit confidence as a direct input, though other cues may proxy it. Primary is full with mining. Refit both numeric gates. Verify gradients, zero correction, winner mapping, paired changes, first and rolling. Require >=85% correct at measured +/-90 and both errors <1%. No independent validation on these 387 development products.

## Results

Run winner_residual.py. [Counts](winner-residual.csv), [gates](winner-residual-audit.csv), [fits](winner-residual-fit.csv), [negative counts](winner-residual-mined.csv), [paired changes](winner-residual-paired.csv). Control, unchanged ranking, raw scores, winner mapping, gradient and mass checks passed. Original hard tails contained 35 source products and 43 directed pairs per fold. Opposite-half tails contained 65 and 58 sources with 92 and 88 directed pairs. Exact ties increased one tail to 5.04% of its negative mass.

First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Suffix indicates residual input count. Raw pass totals can change after calibration.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|877 + 750|6666|46|55455|
|All 2|1187 / 18|56600|718 + 694|3718|104|55636|
|Hard 2|1190 / 16|56520|629 + 680|3718|111|55815|
|All 33|1188 / 24|56984|753 + 590|4268|81|56314|
|Hard 33|1182 / 30|56424|781 + 592|4246|83|55684|

Primary hard 33 gained 1031 hits and lost 2831 against cyclic, preventing 767 unfamiliar accepts and introducing 513. Compared with all 33 it lost 560 correct hits and added 30 unfamiliar accepts. The unmined full model improved the per-fold hindsight total by 859 over cyclic but remained 1582 hits short. No variant passed. Repeated gallery shifts and partial cross-fitting limit interpretation.
