# Joint enrollment and side-view statistics

Two reviewers approved this development experiment. [Chen et al.](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/eccv_2012_bayesian.pdf) compare joint face distributions. Here estimate separate regularized covariances directly for true and same-panel wrong product pairs. Binary signs are non-Gaussian, so use the likelihood ratio only as a feature.

Freeze [assisted full](kiss_metric.md) projections including 48 extra training references. Use 252 former original evaluation IDs (251 families) for covariance training only, at zero start. Each of six panels provides 84 genuine pairs and 84 times 41 nonmates. Per neural branch concatenate unit continuous side projection with unit decoded enrollment signs. Verify matching role marginals between classes and use population covariance plus 1 or 10 times trace/dimension on the diagonal. Cholesky solves and log determinants. Check expanded quadratic scores against direct solves. Report shared storage and computation separately from the unchanged 64 bytes.

Compare the control with adding both branch log likelihood ratios at each ridge to the 15 comparison inputs. Standardize and fit smooth weights on the original 240 training IDs, calibrate on separate 240, both start zero. Same 823/411840 pair cap and confidence strictly above all absent calibration winners. Evaluate on all four starts of 387 extra development products with first and cyclic galleries. Verify control parity. Separate cardinal and oblique starts and report [retrospective budgets](mask_energy.md) separately. Stronger ridge may reduce overfit because many pairs reuse the same photos. Same >=85% accepted correct at measured +/-90 degrees and <1% each pair errors and unfamiliar accepts. No independent test.

## Findings

[Code](joint_gaussian.py), [counts](joint-gaussian.csv), [weights](joint-gaussian-weights.csv), [retrospective limits](joint-gaussian-budget.csv). Control counts and gates reproduced. Marginal, serialization and direct quadratic checks passed. Features 15/16 are DINO at ridge 1/10 and 17/18 are SigLIP in the same order. Both learned terms were positive in each model.

|Arm|First hits /704|First absent accepts /2392|Rolling hits /68112|Rank first|Absent accepts /251432|False pairs /6961856|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full|475|17|39032|66046|1600|33286|42408|
|Joint 1|457|14|37030|66099|1460|45232|42039|
|Joint 10|410|10|30417|65956|735|28204|42774|

No wrong known accepts. For starts 0 and 90 the three arms accepted 18578, 17635 and 14971 correct out of 34056. For starts 45 and 135 they accepted 20454, 19395 and 15446 out of 34056. Both additions lost correct accepts in every category. The stronger ridge cut unfamiliar accepts by 865 but lost 8615 correct accepts. Choosing thresholds using evaluation labels recovered only 366 more hits than control at the same retrospective budgets. These are repeated development measurements. Reject both additions.

Each ridge needs two dense quadratic forms, means and intercepts totaling 2627600 shared float64 bytes (excluding downstream standardization and fusion). This research script evaluates both. Per branch of width d, a single query against 22 decoded records computes one query quadratic, 22 gallery quadratics and one cross projection plus 22 dot products. The matrix products require 24 d^2 + 22 d multiply-accumulates, excluding final reductions and scaling. No persistent per-object cache. No measured edge latency or energy.
