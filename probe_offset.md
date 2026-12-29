# Learning a query-specific decision offset

[Quality-aware calibration](https://arxiv.org/abs/2609.01221) motivates estimating decision difficulty from the incoming image. Unlike [expected_view](expected_view.md), predict two boundaries at query time with no added enrollment bytes. Both reviewers approved. Full-panel rival strength may differ from a 22-entry gallery. The opposite development half also contributes to the metric and bank, so predictions may be optimistic.

Freeze gate_sweep centroid. Train on six former original evaluation panels of 42 at start zero and the opposite development half at four starts. Use equal source mass, equal IDs within each, total weight 252. For each training query use the midpoint of its genuine primary score and strongest nonmate primary score. Separately average the genuine secondary score plus half the signed primary lead and the primary rival's secondary score plus half its lead after removing the mate. No candidate from another panel.

Fit ridge with unit penalty, training-weighted centering and no intercept penalty. Compare unchanged, standardized log crop width/height, concatenated original centered unit neural vectors divided by sqrt(2), and both (primary). Subtract predicted deviations once per probe from all primary scores and from the original confidence respectively. Original ranks and gaps must match. Labels, panel size and other evaluation queries are unavailable to prediction. Audit calibration residuals and post-fit development errors by start. Repeat joint calibration, first and rolling metrics and retrospective limits separately. Same 64 bytes, measured +/-90, >=85% correct accepted, both error rates below 1%. No fresh holdout.

## Results

All original decisions reproduced. Winners and gaps stayed fixed. [Counts](probe-offset.csv), [cutoffs](probe-offset-audit.csv), [prediction errors and ranges](probe-offset-fit.csv).

|Query adjustment|First correct /1408|First unfamiliar /1688|Rolling correct /68112|Unknown folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight correct|
|---|---:|---:|---:|---:|---:|---:|---:|
|None|1084|11|51139|367 + 426|4290|31|52404|
|Aspect|1069|11|50549|339 + 412|4004|14|52451|
|Neural|1145|14|54195|473 + 441|2156|107|55287|
|Both|1160|15|55421|548 + 439|3212|54|55328|

Both gained 4282 hits, 3168 on pillows. Calibration RMSE for raw/confidence fell from 2.03/1.54 to 1.44/1.23 and development from 2.49/2.53 to 2.01/2.12. However 548 unfamiliar accepts in fold 0 exceed its limit of 466. This explains why observed hits exceed the constrained retrospective result. Fold 0 had 27726 hits against 27142 feasible in hindsight, fold 1 had 27695 against 28186. Verified denominators and feasibility for all arms and folds. Neural pooled 914/91672 (0.997%) but missed fold 0 by seven. Both methods let through 272/6168 unfamiliar stool searches. Development only, shifts repeat probes. No promotion.
