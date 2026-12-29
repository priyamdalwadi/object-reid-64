# Can category-matched verifier training transfer to different objects?

Two agents reviewed this development experiment. [Open-set uncertainty](https://arxiv.org/abs/2408.14229) motivates testing the final decision separately from ranking. Earlier [domain folds](domain_fold.md) adapted the pair scorer and calibration. Here freeze both the assisted full fingerprint and pair scorer from [survivor](survivor.md), including its disjoint 48 reference products. Use the wider calibration pair cap 1441/411840 and confidence strictly above all unfamiliar original calibration winners at start zero, recalibrated separately per verifier.

Rebuild the same two halves by category as domain_fold. Verify full original and extra controls before splitting. Keep every family and orientation together. Evaluate each half once, with 22 enrolled per gallery and every probe in that half. Compare six arms on the identical gallery shifts within each fold. Train on out-of-fold original searches as in survivor or solely on searches constructed entirely within the opposite halves of all four extra categories. Normalize training weight to 240 total, equal per source, 22/40 on known searches (including incorrect winners), 18/40 on absent. The same weighting applies to standardization. The original arm reduces to 1/320 per row.

Use C=1 logistic regression on top and gap or all 17 inputs and histogram gradient boosting on 17 inputs with depth 3, 80 iterations, learning rate .08, minimum 40 rows, L2 1, seed 2026 and no early stopping. Both reviewers expect the 17-input logistic to transfer more reliably than trees. The original calibration panels might not represent target impostors. Check raw and rank parity, first and rolling results, fold and category. Report hindsight strict <1% unfamiliar cutoff per fold with fixed raw gate, rejecting ties atomically. Targets remain >=85% correct accepted at measured +/-90 degrees, <1% unfamiliar accepts and pair errors, 64 bytes. Gallery sizes stay fixed but pool sizes and competitors differ from the full test. These previously inspected products are development only.

## Development results

Both original full-pool logistic controls reproduced, including thresholds, before the two-way split. All six arms ranked the same 65821/68112 first, with 22352/3447136 raw nonmate passes and zero accepted wrong known. Rolling observations repeat identities. The diagnostic uses a separate retrospective confidence cutoff per fold, retaining the fixed raw rule.

|Training and model|Hits /68112|Unfamiliar /91672|First hits /1408|First unfamiliar /1688|Diagnostic hits|
|---|---:|---:|---:|---:|---:|
|Source logistic 2|39654|571|863|16|43649|
|Target logistic 2|38556|541|835|12|43772|
|Source logistic 17|36215|400|788|12|45916|
|Target logistic 17|39352|703|854|20|44126|
|Source trees|24805|256|566|8|41288|
|Target trees|31364|790|709|21|40961|

Target logistic 17 added 3137 correct accepts and 303 unfamiliar accepts versus source logistic 17. It trailed source logistic 2 by 302 hits and made 132 more unfamiliar errors. At equal retrospective budgets it lost 1790 hits versus source logistic 17. Target trees accepted 180/46632 unfamiliar probes on fold 0 and 610/45040 on fold 1, violating 1% on the latter. The raw scorer was exposed to extra categories through the same 48 references for every arm. Training pool sizes and original calibration mismatch limit interpretation. No improvement over the strongest source control and no promotion.

Run [domain_winner.py](domain_winner.py) in CameraLab after survivor and domain_fold. [Per-fold decisions and cutoffs](domain-winner.csv), [hindsight budgets](domain-winner-budget.csv).
