# Can training recover correct matches rejected by both texture rules?

Two reviewers approved this development test. Following [stacked generalization](https://www.sciencedirect.com/science/article/abs/pii/S0893608005800231), train on the actual score patterns rather than choosing between frozen decisions. Use [selective](selective.md) multiscale 64-byte records, unchanged primary winner, raw gate and both secondary controls.

In each evaluation fold use only opposite-half products for target training. For each category in that training half, omit its four starts from target metric moments, refit the blended maps and all three smooth scorers, then collect all cyclic searches of the omitted category within the training half. The 48 disjoint references remain in source moments, so category exposure persists. Fit final maps and scorers on the usual roles before calibration and evaluation. Separately score 252 former original evaluation products at zero start with these final models for optional additional training. Keep original 240 calibration IDs separate.

Fit C=1 logistic after weighted standardization. Positive iff primary winner is unique and correct, keep incorrect known winners as negatives. Require no training primary ties. Use [domain winner](domain_winner.md) weights (per probe ID and start, 22/40 mass known and 18/40 absent). Compare target only and equal target/original mass, total weight 240. Four inputs are primary score and lead, padded and multiscale secondary scores on primary winner. Expanded model adds grouped standardized contributions of each head on winner and difference to the same primary runner-up. Groups are DINO, SigLIP, L, a, b, edge, coverage, plus multiscale texture where present. Verify reconstruction. Both reviewers expect four inputs to transfer better.

Calibrate confidence above all unique absent calibration leaders independently per rule. Verify controls and count hits recovered outside their union, lost from their union, and unfamiliar accepts by fold and start. Separate fixed raw hindsight budgets. Repeated shifts are dependent. Require >=85% accepted correct at measured +/-90 degrees and both errors <1%. No new validation.

## Findings

[Implementation](texture_stack.py), [fit counts](texture-stack-fit.csv), [decisions](texture-stack.csv) and [retrospective budgets](texture-stack-budget.csv). Two incomplete attempts stopped on obsolete reporting variables and a dataset name collision between folds. After repairs both folds completed and both archived controls reproduced exactly. No training ties. All rules retained 66828 first ranks and 17732/3447136 raw pair errors (413/66704 first).

|Rule|First hits /1408|First unknown /856 and /832|Rolling hits /68112|Rolling unknown /46632 and /45040|Rescued / lost vs union|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Pad|1034|16, 4|48763|583, 371|0 / 953|0|48479|
|Multi|1023|13, 0|47217|400, 283|0 / 2499|0|49981|
|Target 4|970|9, 4|45318|296, 393|192 / 4590|0|49805|
|Target 48|838|15, 0|40769|403, 170|1065 / 10012|14|49851|
|Mix 4|960|9, 0|44689|298, 222|13 / 5040|0|50406|
|Mix 48|976|14, 2|46775|390, 300|1733 / 4674|14|51151|

The two controls together recognized 49716 searches. Mix 48 recovered the most additional genuine hits and blocked 97 of 650 shared false accepts, but introduced 53 unfamiliar accepts outside either control. It lost 4674 previously recognized searches and made 14 wrong known accepts. All rules exceeded the first-gallery unfamiliar budget of eight in fold zero.

Even if every rescue were distinct, switching among these six frozen decisions could recover at most 49716 + 192 + 1065 + 13 + 1733 = 52719 hits, below 57896 required. This bound concerns only those decisions. The hindsight column separately uses evaluation labels to select confidence thresholds with fixed raw gates. No promotion. Gallery shifts are dependent and no independent objects were tested.
