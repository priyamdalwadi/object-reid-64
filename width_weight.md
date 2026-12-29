# Training emphasis for difficult quarter turns

Both reviewers approved this ALOI development study. [Group reweighting](https://proceedings.mlr.press/v139/liu21f.html) motivates emphasizing difficult examples. Here the group is defined in advance using only fitting identities for the loss. Reproduce [native and maximum query scores](query_warp.md) on PP16 at 64 bytes. Freeze feature maps, supports, original scalers and gates procedure. Refit the head with multipliers 2 and 4 on positives only or on both classes, alongside each original control.

Use original foreground column counts in the warp cache. Flag a fitting identity when either valid side differs from its two valid enrollment views' geometric mean width by a factor of two or more, in either direction. Use the same log comparison as the earlier evaluation diagnostic. Missing matches cannot qualify. Apply to all eligible rows from the same query ID, including both sides. Preserve initial weights within each class before multiplication and normalize to unit class totals. Weights apply to mean and smooth tail expectations and the fitted tail cutoff. Retain 5% negative and 30% identity-positive tail fractions. No group-dependent inference. Training-only weighting adds no persistent object bytes or inference passes.

Check fit ID order, disjointness, numerical gradients, convergence and original parity. Report eligible counts, effective identity counts, paired changes, wrong known, false pairs, unfamiliar accepts, both directions and original large-change probe results separate from other usable trials. Increased positive emphasis could cause more lookalike accepts or reduce recognition on ordinary views. No reserve access.

## Results

All 30 fits converged (largest gradient 7.0e-7 or smaller, gradient check error below 7e-11). Only 34/126, 11/127 and 12/128 fitting IDs qualified respectively. The hardest evaluation panel had just 11 qualifying training examples. Controls reproduce the previous counts.

Every weighting lost correct accepts across rotations. Native positive doubling recovered 12 large-change hits but lost 54 net overall and accepted 998 unfamiliar probes in 99,120. Maximum with both classes quadrupled cut unfamiliar accepts from 657 to 600 but lost 93 net hits. All variants lost recognition on panel 1. Retain the controls for research only. Repeated galleries share identities and the reserve remains untouched.

[Implementation](width_weight.py) | [Outcomes](width-weight.csv) | [Fit diagnostics](width-weight-fit.csv)
