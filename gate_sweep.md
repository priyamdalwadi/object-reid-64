# Can changing both cutoffs rescue reference-assisted matching?

Pre-run review by two agents. [Constrained classification](https://arxiv.org/abs/1608.03109) motivates explicit error limits. No statistical guarantee for correlated searches here. Keep all four [query_margin](query_margin.md) representations and training, 64 bytes, unique primary winners, full denominators and raw nonmate counts independent of confidence.

On original calibration alone maximize accepted correct hits under at most 0.5% raw and 0.2% unfamiliar. Break ties by fewer unfamiliar then fewer raw passes then highest primary threshold then highest confidence threshold. Include reject-all. Transfer without refitting to first and rolling galleries, show both folds. Same 85% at measured +/-90 and strictly below 1% for both errors.

Separately compute exact retrospective rolling maxima per fold under strict error limits and minimum unfamiliar errors for 85% retaining the raw cap. Allow two shared thresholds per fold only. Include tied scores atomically, verify small exhaustive cases and reproduce original rows. Expect larger hindsight gains than calibration transfer. These bounds use evaluation labels, cannot be deployed, and do not cover new features, reranking or alternative gate shapes.
