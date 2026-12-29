# How far can category-specific thresholds go?

Two reviewers approved this retrospective diagnostic. [Subgroup-specific ROC analysis](https://www.sciencedirect.com/science/article/pii/S0895435623001427) motivates checking whether score distributions differ between categories. Replay the [dual gate](dual_gate.md) scaled score with original lead, frozen rank and unique winner, 64 bytes per object. Verify first and rolling controls. Only rolling outcomes enter optimization.

Use [exact threshold allocation](template_veto.md) including reject-all and whole tied scores. Count only correctly ranked accepted hits and unfamiliar accepts, retaining all denominators. Group by fold, then refine with category, then winner disagreement (mean absolute decoded step >=2), then enrollment start. Use the actual winner even if the object is absent. Allocate floor((N-1)/100) unfamiliar errors once across all groups in a scope. Analyze each fold and the pooled budget. Compute maximum correct under this limit and minimum unfamiliar accepts for >=85% correct. Check against exhaustive small cases and verify monotonicity under refinement and removal of the pair screen.

First keep the original pair gate and verify its <1% rate. Then remove it entirely as a separate optimistic diagnostic without any pair guarantee. Report group support and category-specific counts. Evaluation labels are privileged and small groups may overfit. No thresholds from this study for deployment. No independent validation.

## Pre-run correction

Both reviewers checked a correction before scoring. Removing the raw filter can restore high-confidence impostors, so the ungated comparison is sensitivity only. Add a privileged relaxation retaining every correctly ranked unique winner but charging only absent winners passing the frozen raw gate. This dominates both cases and every uniformly looser raw filter. Check dominance there instead of asserting raw removal alone helps. This does not bound stricter raw screens.

## Results

[Replay and optimization](category_limit.py), [exact counts](category-limit.csv), [group sizes](category-limit-support.csv). Exhaustive small tests, first and rolling control checks, per-fold confidence budget checks and all monotonicity checks passed. Raw pair errors were 17908/3447136 with the fixed screen. One pooled budget allowed 916 unfamiliar accepts out of 91672. Need 57896/68112 correct.

|Nested groups|Fixed screen|No screen|Privileged|Minimum charged unfamiliar at 85%, privileged|
|---|---:|---:|---:|---:|
|Fold|49299|48859|49644|2557|
|Add category|50699|50564|51213|2177|
|Add winner disagreement|51516|51551|52175|2031|
|Add start|53937|54179|55792|1232|

At fixed screen category-specific thresholds reached 74.43% in hindsight. Even 64 privileged groups reached 81.91%, short by 2104. Eleven groups had no charged unfamiliar winners and three lacked known probes. Removing the raw screen without privilege reduced the two-group optimum by 440.

Before any hindsight adjustment, fixtures had 17520/21472 hits and 113/38064 unfamiliar accepts, pillows 8870/21296 and 403/37272, planters 11684/13552 and 95/10168, stools 10285/11792 and 267/6168. The pooled rate concealed 4.33% unfamiliar accepts for stools. Repeated shifts are dependent. These bounds apply to the specified confidence and partitions only. No deployment or independent test.
