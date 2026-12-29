# Calibrating on the most confusing view of each identity

Two reviewers approved this follow-up. [Cluster-level calibration](https://nampy.readthedocs.io/en/latest/user_guide/quantile_inference.html) motivates grouping repeated views. This is a development heuristic with shared galleries, without a coverage guarantee.

Freeze the four [lookalike heads](lookalikes.md), all 64-byte codes and pair floors. For each of 240 calibration spins find the largest top plus half gap among its 18 absent gallery shifts and both sides, independently of the raw floor. Reject ties, using negative infinity if no unique winner. Compare prior gate with thresholds just above the third, second and first highest identity maxima, allowing 2, 1 or 0 affected IDs. Require original parity and nested decisions for the three budgets. The maximum can cause excessive rejection. No refitting or change to known decisions outside this rule.

Report both first and rolling counts, lost hits, offending spins and families and distinct ordered impostor pairs per panel. First galleries have 120 unique unfamiliar IDs and all shifts 252, with 20 absent shifts each. Repeated comparisons cannot establish a population rate. Same development data only.
