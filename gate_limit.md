# Can different thresholds alone fix the errors?

Two agents reviewed this hindsight diagnostic before running it. Replay only the [fixed smooth model](fixed_transfer.md), checking both official scopes against saved results. For each of ten development panels and each scope separately, keep rankings fixed and maximize hits over all raw and confidence cutoffs under strict local error budgets. Never reuse or release selected cutoffs. This cannot establish deployable performance or a pooled optimum.

The pair budget is floor((nonmates - 1)/100) before confidence rejection. Start with the lowest allowed raw cutoff. Count its correctly ranked survivors to bound any later decision. Also try each distinct correct raw winner at or above that point, plus reject-all. Any nonempty feasible hit set survives tightening to its lowest accepted correct raw score. For each candidate cutoff, consider only unique unfamiliar winners passing raw, but retain all absent searches as denominator. If more than floor((absent - 1)/100) pass, require confidence strictly above the first excess score. This rejects ties together. Check the optimum against ranking and any feasible original decisions.

## Results

[Per-panel bounds](gate-limit.csv). Official thresholds and counts reproduced in all twenty cases. Under rolling evaluation all six original panels individually have feasible hindsight solutions, including sofas at 1694/1848. None of the four transfer categories does.

| Transfer category | Ranked correctly | Pair constraint only | Both constraints | Needed |
|---|---:|---:|---:|---:|
| Light fixture |5286|5050|4136|4563|
| Pillow |5142|3767|1708|4526|
| Planter |3357|3102|2604|2880|
| Stool |2934|2934|1430|2506|

Even without the unfamiliar-search constraint, the pillow pair threshold alone prevents enough correct hits. Its pair score needs better separation. For stools the pair threshold can retain every correct leader, yet rejection of unfamiliar winners cuts the maximum to 1430/2948. A different confidence score is needed there. First-gallery hindsight also falls short for lights and pillows. Planters and stools pass that isolated check, illustrating why a single gallery is insufficient. These bounds are specific to the fixed scoring rules and per-panel constraints, and say nothing about an optimum under pooled errors.
