# Hindsight limits on the rotating galleries

Two agents reviewed this development diagnostic. [Open-set identification](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w6/papers/Gunther_Toward_Open-Set_Face_CVPR_2017_paper.pdf) motivates separating ranking from reject decisions. Extend the [earlier threshold enumeration](limits.md) to all overlapping shifts. Freeze [N2P0 and the four-direction half-strength variant](nuisance.md). Require exact replay of all archived shift counts. Do not open validation data.

Compare raw score alone, raw and gap, raw and top plus half gap, and global additive adjustments to each fold's original raw and top plus half gap gates. For the last case subtract the original gates before searching, verify zero offsets and permit adjustments of either sign. Preserve the winner, reject ties. Count every wrong pair at the raw floor before any veto. Test shift zero separately. For each family compute one shared optimum under pooled budgets. Separately compute each category's own optimum with its own budgets, grouping all chair panels together. These are different questions. A category-wise optimum uses the evaluation labels, so it cannot be used as a calibration estimate.

For either error metric allow at most (N-1)//100 events with the full denominator N. Enumerate reject-all and every distinct raw score of a correctly ranked probe that satisfies the pair budget. Raising a floor to the weakest accepted correct score preserves all hits. Among eligible unique unfamiliar winners, exclude the first score beyond the allowance and all tied scores using nextafter toward positive infinity. This weakest feasible second gate maximizes hits at that floor. Return a maximizer, verify its counts, report correlation and no independent claims.

[Enumeration](ceilings.py), [results](ceilings.csv). Run ceilings.py after nuisance.py from CameraLab. Both models matched every shift including original gate values. Zero offsets reproduced the published pooled counts. Maximum hits under both strict error budgets using a shared rule follow. First requires 374/440 and all shifts require 39158/46068.

| Scores and scope | Raw | Gap | Sum | Offsets |
|---|---:|---:|---:|---:|
| N2P0 first |346|346|355|350|
| Projected first |344|355|357|351|
| N2P0 all |35116|35404|36115|35829|
| Projected all |35202|35716|36298|36163|

Even in hindsight the best of these shared rules achieved only 78.79% on all shifts. Under category-specific budgets projected sum gave 14014/14520 chairs but only 1351/5324 pillows. These bounds apply only to these score matrices and rule families. Threshold tuning alone within these families cannot reach 85%.

## Nonlinear pair scoring

Two reviewers approved a development comparison on the projected four-direction half-strength records. Related [biometric score fusion](https://www.cse.msu.edu/~rossarun/pubs/RossDecisionFusionCorrelation_CVPRW2008.pdf) and [monotone tree constraints](https://scikit-learn.org/stable/modules/ensemble.html#monotonic-constraints). Test whether a strong cue can compensate differently when other cues disagree. Reproduce original logistic mass 24. Compare unconstrained and monotone histogram boosting on eight base channels, and monotone boosting with twelve additional summaries. For each of six channels take log1p of absolute mean signed residual and log1p of population SD over four quantiles, side query minus decoded record. Constrain higher neural agreement positive, higher original profile distances negative, additional summaries free. Record stays 64 bytes.

Use the original hue.py training panels and nested folds, identical relative weights and total weight 2400 in every tree fit with L2 1. Log loss, 80 iterations, step 0.08, maximum 7 leaves, depth 3, minimum leaf 32, 255 bins, seed 2026, no early stopping. Per-arm in-memory cache keyed by included training categories. Use decision logits with the same independent raw and half-gap calibration per arm. Reject tied winners without jitter. Compare original and all overlapping shifts. Report ties, rank, shared serialized model size, scoring time excluding extraction and worst panel error. No holdout use.
