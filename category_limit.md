# How far can category-specific thresholds go?

Two reviewers approved this retrospective diagnostic. [Subgroup-specific ROC analysis](https://www.sciencedirect.com/science/article/pii/S0895435623001427) motivates checking whether score distributions differ between categories. Replay the [dual gate](dual_gate.md) scaled score with original lead, frozen rank and unique winner, 64 bytes per object. Verify first and rolling controls. Only rolling outcomes enter optimization.

Use [exact threshold allocation](template_veto.md) including reject-all and whole tied scores. Count only correctly ranked accepted hits and unfamiliar accepts, retaining all denominators. Group by fold, then refine with category, then winner disagreement (mean absolute decoded step >=2), then enrollment start. Use the actual winner even if the object is absent. Allocate floor((N-1)/100) unfamiliar errors once across all groups in a scope. Analyze each fold and the pooled budget. Compute maximum correct under this limit and minimum unfamiliar accepts for >=85% correct. Check against exhaustive small cases and verify monotonicity under refinement and removal of the pair screen.

First keep the original pair gate and verify its <1% rate. Then remove it entirely as a separate optimistic diagnostic without any pair guarantee. Report group support and category-specific counts. Evaluation labels are privileged and small groups may overfit. No thresholds from this study for deployment. No independent validation.

## Pre-run correction

Both reviewers checked a correction before scoring. Removing the raw filter can restore high-confidence impostors, so the ungated comparison is sensitivity only. Add a privileged relaxation retaining every correctly ranked unique winner but charging only absent winners passing the frozen raw gate. This dominates both cases and every uniformly looser raw filter. Check dominance there instead of asserting raw removal alone helps. This does not bound stricter raw screens.
