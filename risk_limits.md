# What changes at equal false-match budgets?

Both reviewers approved this retrospective development diagnostic. [NIST identification metrics](https://pages.nist.gov/frvt/html/frvt1N.html) motivate separating absent searches from individual comparisons. Reproduce all [panel risk](panel_risk.md) counts. Compare all three heads on the same original and extra rolling panels. Keep denominators, unique correct winners and indivisible score ties.

1. At strict integer budgets floor((N-1)/100), measure raw-only correct winners subject to the pair cap and independently confidence-only correct winners subject to the absent cap. Neither enforces both.
2. Reuse [monotone closure](monotone_bound.md) to bound hits with both caps and shared raw floor plus any monotone acceptance in top score and gap.
3. Relax to separate raw thresholds per panel/start without absent constraints. Maximize q hits minus p false pairs per cell. Add p times the pooled pair budget once, divide by q and round down. Minimize across a fixed multiplier grid. Also repeat the [separate monotone relaxation](lag_bound.md) without pair limits. These are optimistic bounds. Test small cases exhaustively and check coverage of feasible observations.

Changing score scale alone should leave the single-score comparisons unchanged. If even the relaxed limits miss, category-specific thresholds alone cannot rescue this representation and scorer. No tuning, deployment, new data or inference about independent validation.
