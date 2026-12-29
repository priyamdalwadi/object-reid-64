# Do a few strong sign contradictions identify lookalikes?

Two reviewers approved this development comparison. [Li's sign-full projections](https://arxiv.org/abs/1805.00533) motivate using the continuous query together with stored signs. Keep [KISS assisted full](kiss_metric.md) records identical for every arm. Use one unit projected query y per branch, width m, enrollment signs b. Zero is positive.

Keep the original 15 features in all arms. Append per branch either the fraction of sign disagreements, the sum of squared query entries with disagreeing signs, two smooth score features, or all four inputs. For each smooth feature average log Phi(b_i y_i sqrt(m) r/sqrt(1-r squared)) with r fixed at 0.5 and 0.9, using stable log_ndtr. This conditional Gaussian expression with unit normalization is a heuristic score. Strong contradictions may matter more than total mismatch count. Large r risks overpenalizing genuine changes. Check direct computation, unit norms, zero convention, packed identity and coefficient changes under redundant features.

Repeat smooth training, calibration (823 raw passes and above all absent confidence scores), first and rolling galleries and all development starts. Reproduce full baseline. Report the [same diagnostic](mask_energy.md) using hindsight strict raw then absent limits, separately from calibrated decisions. Require 85% accepted correct at +/-90 degrees and below 1% each unfamiliar and pair errors at 64 bytes. The same 48 extra references contributed to metric learning. No new validation.

## Results

The full control reproduced including cutoffs. Every variant used the very same packed arrays, with no added enrollment state. Direct per-coordinate checks on sample pairs including synthetic zero coordinates matched the matrix formulas. Rolling galleries reuse the same images.

|Inputs added|Original hits /11088|Extra hits /68112|Extra absent /251432|Extra false pairs /6961856|Extra rank first|Diagnostic hits|
|---|---:|---:|---:|---:|---:|---:|
|None|9291|39032|1600|33286|66046|42408|
|Rate|9145|37462|1563|32846|66247|41800|
|Energy|9501|39729|1836|32208|66163|41757|
|Smooth|9795|40404|2352|34122|66390|40949|
|All|9507|38894|1989|31878|66392|41077|

Smooth gave 88.34% original recognition, 4/10080 absent accepts and 1320/454608 pair passes. Extra rolling recognition rose 1372 hits versus control but at the cost of 752 more unfamiliar accepts. First extra galleries had 483/704 hits and 38/2392 unfamiliar accepts (1.59%). No wrong known accepts. Even though every new variant improved extra ranking, none beat the control on retrospective hits under the same strict pair and unfamiliar budgets with the fixed confidence formula.

Standardized cosine coefficients for DINO and SigLIP dropped from 1.067 and 2.484 to 0.264 and 0.755 with all features. The energy coefficients shifted from -0.458 and -0.943 alone to -0.155 and -0.294 jointly. Signs stayed consistent but the inputs share evidence. No promotion.

Run [probit.py](probit.py) from CameraLab after kiss_metric. [Decisions](probit.csv), [retrospective comparison](probit-budget.csv), [weights](probit-weights.csv). Indices 15 through 18 are DINO rate, energy and the two smooth terms in increasing r order. Indices 19 through 22 use the same order for SigLIP. Index -1 is the intercept.
