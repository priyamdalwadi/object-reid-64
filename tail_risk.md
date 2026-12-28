# Learning from the hardest training pairs

Both reviewers approved this development study. [Conditional value at risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) and [partial AUC training](https://proceedings.mlr.press/v162/zhu22g.html) motivate emphasizing high losses. Our objective is a classwise logistic surrogate. It does not directly optimize gallery error.

Repeat both [64-axis physical models](invariant.md), learned on four or twelve views. Freeze packed 64-byte records, cross-fitting on four disjoint groups of 32, balanced weights, weighted standardization, original calibration rule, invalid trials and unique-winner requirement. Compare the original logistic scorer, the same objective at higher solver precision, targeting the worst 5% or 1% of negative losses, and targeting 1% of negative and 15% of positive losses together.

Each class has weight one half. For a targeted class replace half its mean loss by the minimum over t of t + E[0.02 log(1+exp((loss-t)/0.02))]/alpha. Normalize weights within class. Add squared coefficient norm divided by 48, leaving intercept and thresholds free. Use L-BFGS-B with analytic derivatives, gtol 1e-9, ftol 1e-13 and 2000 iteration cap. Check numerical gradients, convergence, tail concentration, rank, ties, both errors and raw floor losses. A few recurring lookalikes may dominate. Smaller score spread could also reduce genuine acceptance. No independent data.

## Development results

Run [tail_risk.py](tail_risk.py) after the invariant study. [Panel and pooled counts](tail-risk.csv), [solver and concentration diagnostics](tail-risk-fit.csv). Every original count reproduced. All 24 new fits converged with maximum absolute gradient below 2.1e-7 and maximum central difference discrepancy below 1e-10 at initialization. The 1% negative-only arm had 69 to 76 losses at or above the fitted tail threshold per fold, spanning 35 to 43 query and 38 to 41 gallery identities. The largest query identity contributed at most 6.29% of normalized smooth tail mass. There were no eligible first-place ties.

| Training views and loss | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | Rank /18480 |
|---|---:|---:|---:|---:|---:|---:|
| Four original |103|9|13404|824|3806|17969|
| Four precise |103|9|13404|824|3806|17969|
| Four 5% |104|9|13581|825|4092|17980|
| Four 1% |102|12|13455|949|3894|17976|
| Four both |103|12|13433|794|4048|17928|
| Twelve original |98|9|13463|855|4774|17966|
| Twelve precise |98|9|13463|855|4774|17966|
| Twelve 5% |102|12|13602|931|4774|17998|
| Twelve 1% |102|12|13665|1008|4642|17948|
| Twelve both |104|14|13596|968|4774|17973|

The 5% objective gained 177 hits on four views, adding one unfamiliar accept and 286 false pairs. Its three rolling panels had 315, 237 and 273 unfamiliar accepts out of 33040 each. The twelve-view 5% arm had 21 more hits but exceeded the unfamiliar limit in panel zero (353/33040). The twelve-view 1% arm exceeded the pooled unfamiliar budget by 17. No arm passed the first galleries, which require 113 hits and at most seven unfamiliar accepts. The 420 development IDs recur across shifts. None of these comparisons constitute independent confirmation.
