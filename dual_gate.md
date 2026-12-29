# Preserve ranking and use disagreement only for confidence

Two reviewers approved this development test. [Score fusion](https://www.sciencedirect.com/science/article/pii/S0031320305000592) motivates checking scale differences. Reproduce both [hetero](hetero.md) replace and scaled smooth heads from the same 64 bytes. Freeze the replace winner, reject ties, preserve original raw threshold, scores and pair errors. For that winner compute the scaled score and its signed lead over the best other scaled candidate. Do not promote a new identity.

Compare original confidence, scaled score plus half scaled lead, their arithmetic mean, scaled score with half original lead and original score with half scaled lead. Preserve negative leads. Calibrate each above all valid unfamiliar calibration winners before raw filtering. Report original vs scaled logit spread and reversals by category and role, first and rolling errors by fold, fixed raw eligibility, disagreement strata and hindsight confidence-only budget with fixed raw gate. Same splits, both measured quarter turns, >=85% accepted and both errors <1%. A disagreement may penalize true matches. No independent test.

## Findings

[Implementation](dual_gate.py), [results](dual-gate.csv), [disagreement strata](dual-gate-strata.csv), [signed margins](dual-gate-margins.csv), [fixed raw hindsight](dual-gate-budget.csv). Original gates and counts reproduced. Each rule had 66857 first ranks, 61182 eligible correct, zero wrong known, 17908/3447136 rolling and 415/66704 first false pairs. The hindsight diagnostic here holds the calibrated raw floor fixed, unlike hetero.

|Winner score and lead|First correct /1408|First unknown folds /856 and /832|Rolling correct /68112|High disagreement correct /15532|Rolling unknown folds /46632 and /45040|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|Original|914|11, 0|41878|3582|338, 207|47321|
|Both scaled|1013|10, 3|48048|8597|486, 420|47957|
|Equal mean|962|9, 1|44648|5577|365, 241|48623|
|Scaled score, original lead|1027|15, 4|48359|8461|518, 360|48719|
|Original score, scaled lead|915|9, 0|41803|3844|331, 254|45527|

Scaled scoring preferred another ID on 2196/68112 known and 27911/91672 absent searches, with no ties. Mean panel/start SD of original and scaled scores on the original leader was 1.99 and 1.76 for known and 2.88 and 3.15 for absent. The two logit scales are similar in size but not identical.

Scaled score with original lead gained 6481 hits and kept the original pair passes. Pooled rolling unfamiliar accepts were 878/91672, but 518/46632 in fold zero and 19/1688 across first galleries both exceed 1%. All variants exceeded 1% in the first galleries of fold zero. The arithmetic mean kept both rolling folds below 1% while gaining 2770 hits. No qualifying variant. Repeated development galleries only.
