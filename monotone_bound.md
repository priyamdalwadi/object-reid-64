# How far could any monotone confidence rule get?

Two reviewers approved this retrospective diagnostic. Freeze the [original and relative-gradient models](band_grad.md) on the 387 extra development objects at all four starts. Verify both first and rolling counts. Analyze rolling results pooled and separately by each category and each start. Each grouping has its own budgets and no subgroup results are combined.

Allow any rule whose acceptance cannot decrease as either the top score or the first-to-second gap increases with the other fixed. Require unique leaders and the original form of standalone raw verification. Set its floor as low as possible while allowing at most floor((pair count - 1)/100) nonmates. A higher raw cutoff can be incorporated into the monotone rule. Count all unfamiliar searches in the denominator. Omit wrong known leaders from reward and penalty, preserving the fixed known denominator. No ranking changes.

Following the [maximum closure formulation](https://hochbaum.ieor.berkeley.edu/files/ieor266_11.pdf), a selected point forces all dominating points to be selected. Sweep increasing top scores, allowing the minimum accepted gap to stay fixed or decrease. Handle tied top scores simultaneously. For all nonnegative prices p/16 with p zero or a power of two from 1 through 4096, maximize 16 times hits minus p times accepted unfamiliar searches. With budget B = floor((unfamiliar count - 1)/100), add p times B and divide by 16, rounding down. Every feasible rule satisfies each resulting upper bound. Keep the minimum including the raw ceiling. Verify on exhaustive small tied examples. Bounds may be loose and are not deployable scores. They do not apply to different fingerprints, rankings, or decisions using additional inputs.

## Findings

[Bounds and counts](monotone-bound.csv). Run [monotone_bound.py](monotone_bound.py) after band_grad.py from CameraLab. Both models reproduced the archived decisions at the count level. The integer optimizer matched enumeration of every subset for each of 120 tiny random inputs, including repeated scores. The dynamic program indexes boundaries by number of distinct unfamiliar gaps rejected. For any boundary, expanding down to just above its largest excluded unfamiliar gap cannot add an error. This preserves monotonicity and covers the best weighted utility. At a tied top-score level add the entire block before taking suffix maxima over previous boundaries. Price columns pN give bounds at N/16.

| Fixed model | Actual hits | Ranked first | Pair-only ceiling | Both limits, upper bound | Required |
|---|---:|---:|---:|---:|---:|
| Original |41023|65030|57581|44390|57896|
| Relative gradient |45342|64899|58883|43685|57896|

Among 68112 known searches, the original raw pair threshold alone leaves at most 57581 correct leaders under 69618 false pairs out of 6961856. This is 315 below target, even with perfect downstream rejection. With the additional budget of 2514 unfamiliar accepts in 251432 searches, a shared monotone rule on top score and gap reaches at most 65.17% for the original and 64.14% for relative gradient. Both minima occur at price 64/16. The latter actual count exceeds its bound because 4178 unfamiliar accepts violate the budget.

No single starting angle reached a bound of 85% for either model under its separate budgets. The original pillow bound was 7197/21296. For a meaningful improvement, change the evidence used for pair verification and rejection. These results apply only to these frozen score matrices and deterministic rules. They do not rule out other models, other data, or acceptance using information beyond these two scores. Repeated shifts and angles do not create independent observations.
