# Can stricter pair screens or nonlinear score combinations close the gap?

Two agents reviewed this diagnostic. Extend [category limits](category_limit.md) to any nondecreasing decision on the original primary best score and the scaled winner score plus half original lead. Include all unique winners before screening. Keep the same nested groups and 64-byte inputs. Optimize over upward-closed sets using [monotone closure](monotone_bound.md) with both coordinates tied atomically, exhaustive small checks and reject-all.

For the [Lagrangian bound](https://johnhooker.tepper.cmu.edu/encyLagrangianRevised.pdf) use the existing common P/16 grid. Sum maximum utilities per group, add P times the strict integer unfamiliar budget once per scope, take the minimum and floor after summation. Verify nested partitions, zero penalty and dominance over fixed and ungated threshold solutions. Exclude wrong known winners from utility but keep full denominator. Drop the pair constraint entirely. A bound below 85% rules out these score-only changes even with evaluation labels and without requiring both error limits. A bound above 85% need not be attainable. The exact duality gap is unknown. No new validation or deployed decisions.

## First calculation and reviewed refinement

The initial zero-penalty assertion compared utility in sixteenths to unscaled hits. Correcting its units restored the check. [Coarse grid](category-surface.csv) upper bounds for pooled searches were 52513, 54738, 55520 and 58019 hits as partitions refined. The last is 123 above the target and attained its minimum bound at P=64. Both agents reviewed one refinement before running. Preserve Q=16, add P=32 through 128 in steps of four to the original grid, verify every original utility exactly and require non-increasing bounds. This changes only the mathematical bound.

## Refined limits

Run [category_surface.py](category_surface.py) from CameraLab with --fine after the original invocation. [All utilities](category-fine.csv) include every original value exactly. Exhaustive checks passed. Counts are upper bounds, never demonstrated recognition rates.

|Nested level|Fold 0 /34320|Fold 1 /33792|Pooled /68112|Pooled percent|
|---|---:|---:|---:|---:|
|Fold|25915|26279|52327|76.82|
|Add category|27068|27015|54086|79.41|
|Add winner disagreement|27714|27488|55250|81.12|
|Add starting angle|28801|29046|57973|85.11|

Without starting angle even the third partition falls 2646 hits short. With the exact start the pooled upper bound is 77 above target at P=76. The best of the two feasible threshold counts ignoring the pair constraint is 54179, leaving an interval of 3794 hits for that relaxed problem. The bound leaves pooled feasibility unresolved. Fold 0 alone cannot reach 29172 even with starting angle. The computations use repeated development galleries, privilege evaluation labels and omit the pair constraint. No learned or validated improvement.
