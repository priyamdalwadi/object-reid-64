# Learning separate corrections for verification and search

[Quality-conditioned calibration](https://www.sciencedirect.com/science/article/pii/S0167639315000643) motivates fitting an additive correction using logistic loss. Both reviewers approved. Follow [probe_offset](probe_offset.md) training roles, query-only inputs, standardized log aspect, paired targets, original calibration and both folds. Each fitting query contributes its true and strongest wrong scores with identical inputs and equal weight, total 252 as before.

Compare midpoint ridge .1 for both corrections against separate paired logistic fits for both (primary) or either alone. For each score use fixed slope +1 minus a linear function of centered features and an unpenalized intercept. Sum weighted binary log loss plus .05 times squared coefficient norm. Omit the constant intercept at inference because joint calibration sets both cutoffs. Logistic fitting emphasizes ambiguous pairs but may overfit the strongest rival. Check gradients, control counts, scores, rank and gap preservation, offset ranges and hindsight feasibility. Same 64 bytes, >=85% accepted at measured +/-90 and <1% for both errors. Reused development data only.

## Results

Run probe_split.py. [Decision counts](probe-split.csv), [cutoffs](probe-split-audit.csv), [fits](probe-split-fit.csv), [offset ranges](probe-split-shifts.csv). Control reproduced. Each fit converged in 56-68 iterations, gradient below 0.000002. Logistic offsets across calibration and development ranged from -2.94 to 3.22 raw and -2.98 to 2.64 confidence.

|Logistic adjustment|First correct /1408|First unfamiliar /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Neither|1185|22|56709|780 + 562|7018|14|55770|
|Raw|1157|14|55441|612 + 455|4092|54|55482|
|Confidence|1163|17|55349|375 + 623|3498|70|55875|
|Both|1179|17|56728|784 + 481|4114|113|55339|

Both gained only 19 hits and saved 77 unfamiliar accepts, with 99 additional known mistakes. No arm passed both folds. The confidence-only arm had the highest hindsight capacity but still lacked 2021 hits. These are repeated development searches.
