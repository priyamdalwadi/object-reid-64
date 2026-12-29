# What changes at equal false-match budgets?

Both reviewers approved this retrospective development diagnostic. [NIST identification metrics](https://pages.nist.gov/frvt/html/frvt1N.html) motivate separating absent searches from individual comparisons. Reproduce all [panel risk](panel_risk.md) counts. Compare all three heads on the same original and extra rolling panels. Keep denominators, unique correct winners and indivisible score ties.

1. At strict integer budgets floor((N-1)/100), measure raw-only correct winners subject to the pair cap and independently confidence-only correct winners subject to the absent cap. Neither enforces both.
2. Reuse [monotone closure](monotone_bound.md) to bound hits with both caps and shared raw floor plus any monotone acceptance in top score and gap.
3. Relax to separate raw thresholds per panel/start without absent constraints. Maximize q hits minus p false pairs per cell. Add p times the pooled pair budget once, divide by q and round down. Minimize across a fixed multiplier grid. Also repeat the [separate monotone relaxation](lag_bound.md) without pair limits. These are optimistic bounds. Test small cases exhaustively and check coverage of feasible observations.

Changing score scale alone should leave the single-score comparisons unchanged. If even the relaxed limits miss, category-specific thresholds alone cannot rescue this representation and scorer. No tuning, deployment, new data or inference about independent validation.

## Results

All 132 prior rows reproduced. Small exhaustive checks passed. Percentages below use all 68112 extra known trials. At most 69618 wrong pairs and 2514 unfamiliar accepts are allowed. At least 57896 correct accepts are required.

|Training|Raw only|Confidence only|Shared upper bound, both limits|Separate raw upper bound|Separate monotone upper bound|
|---|---:|---:|---:|---:|---:|
|Control|84.54|62.88|65.17|88.24|71.31|
|Global|83.96|61.99|64.94|88.61|71.63|
|Per panel|83.67|62.26|65.41|88.53|71.85|

At equal absent budgets, the fixed confidence formula alone recovers 42406 correct winners for panel training versus 42827 for the control. The previous gain at calibrated thresholds does not carry over here. Original groups show a different pattern, 10641 versus 10546 of 11088.

Even when ignoring pair errors, allowing knowledge of the category and start and giving each its own rule that only becomes more accepting as top score or margin increases, the best upper bound across the three heads is 48939/68112. That is 8957 short. This applies to the observed rolling trials and these fixed score matrices only. It does not rule out new visual evidence or a verifier using other information. No threshold chosen here is a deployable result.

Run [risk_limits.py](risk_limits.py) from CameraLab after panel_risk. [Counts and multiplier checks](risk-limits.csv) include shared-rule bounds at each penalty. The two separate-rule columns each omit one constraint and cannot be combined into an achieved operating point.
