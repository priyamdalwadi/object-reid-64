# Which groups need new evidence?

Two agents approved this diagnosis before scoring. Inspired by the error isolation idea in [TIDE](https://arxiv.org/abs/2008.08115), compute counterfactual limits for the [original eight excluded fits](excluded_odds.md). No model training, deployment decisions or independent inference. Freeze the original scores. Preserve all denominators and give untouched categories the entire pooled unfamiliar allowance using the same exact dynamic program.

Enumerate all 16 subsets of product types, changing both folds together. A perfect verifier accepts only correct leaders clearing the loosest raw cutoff compatible with the strict per-fit pair cap and rejects every other search. A perfect replacement identifies every known probe and eliminates all unfamiliar and wrong-pair accepts. For untouched fits optimize both thresholds retrospectively with strict per-fit pair caps, then repeat ignoring their pair costs. The relaxed result is an upper bound. A category is necessary to change in this analysis only if replacing every other category perfectly still misses the target under the relaxed bound. Report inclusion-minimal qualifying subsets separately for first and rolling searches. Targets unchanged, 85% correct and <1% each error. These are hypothetical limits, never measured recognition rates.

## Results

Run category_oracle.py from CameraLab. [All subsets](category-oracle.csv) and [rank and eligibility counts](category-oracle-cells.csv). The unchanged model reproduced both original bounds. Totals below are hypothetical correct decisions, not measured model performance. Local and relaxed cases gave identical inclusion-minimal sets.

|Scope|Target|Original hindsight|Minimal sets with perfect verification|Minimal sets with perfect replacement|
|---|---:|---:|---|---|
|First|1197/1408|1177|Lights alone, pillows alone or stools alone|Any one type|
|Rolling|57896/68112|52885|Pillows alone|Pillows alone or all three other types together|

For rolling, the ideal pillow verifier reached 60587 under local pair caps, with 16461 correct pillow leaders eligible out of 21296 queries. Even with no unfamiliar errors on pillows, and the other types optimally using all 916 allowed unfamiliar accepts, at least 13770 of those 16461 pillow decisions must be recovered to pass by changing only pillow verification. This is an optimistic lower requirement. An ideal verifier for all other types together reached 57152, or 57191 relaxing the untouched pillow pair limit. This comparison keeps the raw pair limits on altered groups.

Perfect replacement of all three non-pillow groups would yield 58395 under local caps and 58434 relaxed. Thus no single group is mathematically necessary under unrestricted perfect replacement. Pillows are the only single-group intervention with enough headroom in the rolling test. Focus on why their positive and negative score distributions overlap. These label-aware comparisons keep the full 387-product development scope. They cannot demonstrate a deployable improvement or generalization.
