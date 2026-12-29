# Calibrating on the most confusing view of each identity

Two reviewers approved this follow-up. [Cluster-level calibration](https://nampy.readthedocs.io/en/latest/user_guide/quantile_inference.html) motivates grouping repeated views. This is a development heuristic with shared galleries, without a coverage guarantee.

Freeze the four [lookalike heads](lookalikes.md), all 64-byte codes and pair floors. For each of 240 calibration spins find the largest top plus half gap among its 18 absent gallery shifts and both sides, independently of the raw floor. Reject ties, using negative infinity if no unique winner. Compare prior gate with thresholds just above the third, second and first highest identity maxima, allowing 2, 1 or 0 affected IDs. Require original parity and nested decisions for the three budgets. The maximum can cause excessive rejection. No refitting or change to known decisions outside this rule.

Report both first and rolling counts, lost hits, offending spins and families and distinct ordered impostor pairs per panel. First galleries have 120 unique unfamiliar IDs and all shifts 252, with 20 absent shifts each. Repeated comparisons cannot establish a population rate. Same development data only.

## Results

[Runner](identity_gate.py) and [all 16 settings](identity-gate.csv). Original counts reproduced and tighter identity budgets yielded nested accept sets. All settings retained the same pair errors per head. Results below show the one-ID budget across heads.

| Head | First hits /264 | First unfamiliar /240 | All hits /11088 | All unfamiliar /10080 | Affected IDs /252 | False pairs /454608 |
|---|---:|---:|---:|---:|---:|---:|
| Mixed |238|1|9874|66|5|2332|
| Within |247|1|10180|57|6|2398|
| Four hard |253|3|10457|103|8|2574|
| Smooth |255|3|10561|111|8|2464|

Mixed and within passed both pooled checks at budgets one and two. Within at one yielded the fewest rolling unfamiliar accepts among the passing settings. Its first galleries had 56/10824 false pairs. It still had 31/1680 unfamiliar accepts on chair panel 0 and 19/1680 on tables. Sofas had 1366/1848 correct and 1144/75768 false pairs. The numerical pooled pass is exploratory. No claim about all panels or independent performance.
