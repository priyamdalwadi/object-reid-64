# Which objects and cues drive failures?

Two reviewers approved this development audit. Inspired by [leave-one-covariate-out importance](https://arxiv.org/abs/1604.04173), reproduce the four-view [scaled log](spread.md) model and remove one disjoint group of score inputs at a time before the scaler, 5% loss fit and calibration. Use identical 64-byte serialized records throughout. No reclaimed bytes. Zero-based groups and associated fields are global neural 0,1 (34 bytes including reliability), geometry 2 to 4 (6), light and texture 5,7,8 (6), chroma and signed color 6,9,10 (6), local signs 11 (12). Keep masks and original gates procedure unchanged. Compare paired rescues and losses on first and all shifts.

For the full control audit each panel slot and direction with 22 known and 118 unknown exposures. Record coverage and veto reasons, wrong accepts, distinct ordered unfamiliar-to-gallery confusions, reciprocity and opportunities including invalid trials. Report standardized score contributions by outcome, separating the intercept and half-gap from the same winner and runner. Contributions describe associations only. Repeated shifts can amplify individual pairs. Do not change splits, prune difficult objects or access independent data.

## Findings

[Code](failure.py), [ablation results](failure-results.csv), [per-slot counts](failure-slots.csv), [ordered unfamiliar confusions](failure-pairs.csv), [mean score contributions](failure-terms.csv). Slot indices are zero based within each panel. Opportunities count gallery shifts in which the source was absent and the target enrolled, per probe direction. Contribution rows require two usable candidates. The control reproduced every aggregate count.

| Dropped cues | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|
| None |104|9|13653|881|4114|
| Global networks |99|11|13412|1190|5302|
| Geometry |85|6|11577|960|3894|
| Light and texture |99|8|13195|788|4708|
| Color |79|8|11186|719|3630|
| Patch |103|11|13688|1070|4466|

273 of 420 identities succeeded on every known exposure. 71 never succeeded, including 66 with all required inputs usable. For 40 identities the raw gate alone rejected all 44 known trials despite correct ranking. Color and geometry removal produced the largest losses. The 35 extra hits without patch signs cost 189 additional unfamiliar accepts.

The 881 unfamiliar accepts came from 46 source and 43 target identities, with 53 distinct ordered pairs. The ten most frequent pairs accounted for 392 accepts. Of the 53 pairs, 34 also occurred in reverse. Across the 80 direction-specific confusions, 42 were accepted whenever the pair occurred. These trials are strongly dependent. No error labels enter training.

## Follow-up on consistently hard identities

Two reviewers approved a comparison inspired by [group robustness](https://arxiv.org/abs/1911.08731). Repeat the control and add four training objectives. Keep the same 5% negative tail, regularization, smoothing, solver, gradient checks, splits, scaled log features and calibration as in [tail risk](tail_risk.md). For new arms use equal total positive mass per eligible identity across the four fit groups and equal weights for its available genuine directions. Apply 50% of the positive loss to the smooth worst 15% or 30% of positive rows, or to the worst 15% or 30% of identity-mean positive losses. Only compare row and identity variants at the same fraction to isolate grouping. Retain original positive weighting for exact control parity. Exclude training IDs with neither direction available from the positive loss. Keep every evaluation trial. Record available directions, effective tail identities, both-view hits and errors. A focus on consistently difficult objects may miss one-sided failures or overfit persistent outliers. No reserve access.

### Identity-tail results

[Runner](id_risk.py), [counts](id-risk.csv), [fit diagnostics](id-risk-fit.csv). Original counts reproduced and all analytic gradients passed the checks. The three fitting panels respectively had 124, 127 and 127 IDs with both signs, 2, 0 and 1 with one, and 2, 1 and 0 with neither. Effective positive tail size by inverse squared normalized identity mass was 21.0 to 22.0 for ID15 and 42.7 to 45.7 for ID30.

| Objective | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | Both signs /9240 | Never correct /420 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original |104|9|13653|881|4114|6215|71|
| Row 15% |101|8|13439|707|3476|6149|73|
| ID 15% |101|8|13462|672|3542|6151|72|
| Row 30% |104|10|13584|810|3564|6202|72|
| ID 30% |104|10|13564|807|3542|6183|73|

ID15 reduced unfamiliar accepts by 209 relative to the original, with 317, 148 and 207 of 33040 per rolling panel. It rescued 225 prior misses and lost 416 hits. Grouping improved the 15% arm by 23 hits versus row weighting but lost 20 hits at 30%. No arm reduced the number of objects that never matched. None passed the first galleries. These remain repeated development trials.
