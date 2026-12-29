# Does disagreement between enrollment views change which evidence to trust?

[Quality-dependent fusion](https://www.cse.msu.edu/~rossarun/pubs/RossPohMultibioChapter_2009.pdf) motivates a conditional correction. Both reviewers approved with a main-effect control and expect noisy interactions in thin views. Use the unmined [all33](winner_residual.md) training, grouped shifts, source mass, ridge and intercept throughout. No confidence input beyond the fixed offset. Other inputs may still proxy confidence.

Compute winner disagreement as log1p of the mean absolute decoded step over four channels in supported stored bands, zero if none. Unsupported opposing differences are stored as zero and cannot be distinguished from agreement. Test all33, adding disagreement, then the latter with interactions on log aspect, disagreement or both (primary). Multiply the 33 standardized inputs by tanh of each chosen training-standardized scalar. Do not rescale the products. Aspect is already among the original 33. Keep the linear correction on uncentered inputs for calibration as before, with training-centered interactions.

Verify control decisions, raw parity and gradients. Report paired changes by query width/height below .5 and winner mean absolute step >=2. Same 387 development products, first and rolling, 64 bytes per record, measured +/-90, >=85% and both errors <1%. No independent validation.

## Results

Run winner_quality.py. [Counts](winner-quality.csv), [thresholds](winner-quality-audit.csv), [fits](winner-quality-fit.csv), [paired changes](winner-quality-paired.csv). The all33 replay, raw and gradient checks passed. First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136.

|Rule|First hits / unfamiliar|Rolling hits|Unfamiliar by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|All33|1188 / 24|56984|753 + 590|4268|81|56314|
|Main|1188 / 24|56957|736 + 594|4268|81|56169|
|Aspect|1181 / 24|56251|796 + 517|3718|83|56418|
|Spread|1184 / 16|56787|685 + 497|4268|76|56273|
|Both|1185 / 21|56465|796 + 467|3718|85|56500|

The combined correction gained 530 and lost 1049 hits while preventing 240 and adding 160 unfamiliar accepts. Thin crops gained 197 net hits but incurred 16 extra false accepts. On high disagreement winners, hits fell by 370 and unfamiliar accepts by 58. The spread rule alone saved 161 net unfamiliar accepts with 197 fewer hits, including 138 net saves on low disagreement winners. Even the combined hindsight result missed by 1396. None passed both first and rolling targets.
