# Can changing both cutoffs rescue reference-assisted matching?

Pre-run review by two agents. [Constrained classification](https://arxiv.org/abs/1608.03109) motivates explicit error limits. No statistical guarantee for correlated searches here. Keep all four [query_margin](query_margin.md) representations and training, 64 bytes, unique primary winners, full denominators and raw nonmate counts independent of confidence.

On original calibration alone maximize accepted correct hits under at most 0.5% raw and 0.2% unfamiliar. Break ties by fewer unfamiliar then fewer raw passes then highest primary threshold then highest confidence threshold. Include reject-all. Transfer without refitting to first and rolling galleries, show both folds. Same 85% at measured +/-90 and strictly below 1% for both errors.

Separately compute exact retrospective rolling maxima per fold under strict error limits and minimum unfamiliar errors for 85% retaining the raw cap. Allow two shared thresholds per fold only. Include tied scores atomically, verify small exhaustive cases and reproduce original rows. Expect larger hindsight gains than calibration transfer. These bounds use evaluation labels, cannot be deployed, and do not cover new features, reranking or alternative gate shapes.

## Findings

All 200 brute-force cases with ties passed. All 256 prior rows reproduced exactly. Calibration allowed 2059/411840 raw and 17/8640 unfamiliar. [Transfer counts](gate-sweep.csv), [thresholds and retrospective audit](gate-sweep-audit.csv).

|Method|First hits /1408|First unknown /1688|Rolling hits /68112|Unknown folds /46632 and /45040|Rolling raw /3447136|Wrong known|
|---|---:|---:|---:|---:|---:|---:|
|Control|1139|37|53822|637 + 1095|11792|20|
|Half|1141|39|53902|728 + 1043|11814|20|
|Full|1146|38|54021|749 + 1022|11660|25|
|Centroid|1084|11|51139|367 + 426|4290|31|

Only centroid passed both rolling error limits on each fold. It reached 75.08% with 0.865% unfamiliar accepts and 0.124% raw false pairs. First galleries had 112/66704 raw errors and two accepted known misidentifications. Against the same encoding with prior cutoffs it gained 3478 hits, added 207 unfamiliar accepts and introduced 31 wrong known accepts. Pillows reached only 9700/21296. Planters and stools failed unfamiliar rejection at 282/10168 and 272/6168. Do not promote as validated.

### Exact retrospective diagnostic

Maximize over two scalar cutoffs separately per fold, allowing 17466 and 17005 raw passes and 466 and 450 unfamiliar accepts. Target hits 29172 and 28724. Each nonempty optimum can tighten both cutoffs to accepted genuine boundaries. At a fixed raw cutoff the first forbidden unfamiliar confidence excludes its whole tie, and the weakest surviving genuine sets the tightest confidence cutoff. To minimize unfamiliar accepts at target, use the target-th highest eligible genuine confidence.

|Method|Max hits fold 0|Max hits fold 1|Minimum unfamiliar at target fold 0|Minimum unfamiliar at target fold 1|
|---|---:|---:|---:|---:|
|Control|25762|25240|1504|1634|
|Half|25707|25118|1575|1615|
|Full|25714|25075|1640|1603|
|Centroid|26322|26082|1212|1134|

Even centroid reaches only 52404/68112 (76.94%) under the two separate fold budgets. It would need at least 2346 unfamiliar accepts to reach 85% in each fold. Further scalar threshold changes alone cannot solve this split. This does not constrain different representations or more general decisions. Repeated shifts are dependent. No independent validation.
