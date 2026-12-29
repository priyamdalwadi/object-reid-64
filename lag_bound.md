# Could separate confidence rules for each view solve the problem?

Two reviewers approved this retrospective diagnostic. Reproduce [both four-distance models](lag_profile.md) on the 387 extra development products and compare two upper bounds. Use the [same price grid and closure solver](monotone_bound.md) motivated by [Hochbaum's closure formulation](https://hochbaum.ieor.berkeley.edu/files/ieor266-2012.pdf#page=55). In both cases fix ranking and reject ties. Reward correct unique leaders and penalize unfamiliar accepts. Keep wrong leaders in the denominator. Acceptance can only stay constant or increase when either the top score or lead over second increases holding the other fixed.

1. Shared rule and best possible global raw threshold satisfying the pooled pair limit.
2. Relax both the shared-rule constraint and the pair limit. Give each category and starting angle its own rule with knowledge of the true group. Remove raw filtering altogether. For each common integer price p sum the 16 separate maxima of 16 hits minus p times unfamiliar accepts. Add p times the pooled unfamiliar allowance once and floor-divide by 16. Minimize over prices, including zero. This covers any allocation of unfamiliar errors among groups. Check against brute force on tiny pooled problems and verify ordering at every price.

Verify first and rolling frozen decisions. Only the rolling searches enter the bounds. A bound below 85% excludes this rule class on these scores. A higher bound does not demonstrate feasibility. No test of other evidence, new rankings or independent data. Never combine fingerprints by group.

## Findings

[Run lag_bound.py](lag_bound.py) from CameraLab after lag_profile. [Overall bounds](lag-bound.csv) and [per-cell weighted maxima](lag-utilities.csv). All frozen counts reproduced. The solver matched exhaustive search on 120 individual and 90 grouped tiny cases. At every tested price the relaxed bound was at least the shared bound. In the overall file correct, unknown and fp describe the actual fixed gates. Upper is a limit on possible correct accepts. Columns pN use price N/16, and uN in the cell file is the maximum of 16 times hits minus N times unfamiliar accepts.

| Fingerprint | Ranked first | Shared upper bound | Separate rules without pair filter | Required |
|---|---:|---:|---:|---:|
| Local intensity |65412|45400 (66.65%)|50374 (73.96%)|57896|
| Contrast |65368|44632 (65.53%)|48873 (71.75%)|57896|

Of 68112 known searches, even the larger relaxed bound falls 7522 hits short. The unfamiliar budget is 2514 of 251432. The shared rule also has a budget of 69618 of 6961856 false pairs. The relaxed minima both occur at price 32/16. This rules out repairing these two frozen matchers by category and starting angle thresholds on score and gap, even with hindsight. The repeated searches are dependent. The conclusion does not extend to different rankings, new visual cues or decisions using additional evidence.
