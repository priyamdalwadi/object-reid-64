# Teach rejection by removing the true match for the same photograph

Both reviewers approved. [RankNet](https://www.cse.iitb.ac.in/~soumen/readings/papers/BurgesSRLDHH2005RankNet.pdf) motivates pairwise logistic loss. Use [eight excluded fits](excluded_fusion.md), fixed raw scores, unchanged 64-byte records and 0.1% calibration nonmate allowance. For each calibration side photograph within each start and panel, contrast the mean features when its own record correctly wins against the highest original confidence among 18 absent searches. Average tied maximum features. No positive means no pair. These naturally occurring galleries can also differ in other members.

Use original eight fields or append seven winner comparisons. Cosines for both neural branches, four mean log1p absolute differences over shared valid bands (Lab and edge), and log1p absolute log2 aspect difference. For each width compare original weighted logistic fitting, a control doubling loss only on spins with valid pairs and pointwise plus paired logistic loss with unit mass per eligible spin equally split among its valid probes. Use identical pointwise training scaling before differencing and no intercept in differences. Unit L2 on slopes, free intercept. Fit folds excluding chairs jointly, table, sofa or lamp. Threshold above third eligible unfamiliar spin peak on cross-fitted calibration, then refit on all calibration. Report coverage, score drift, fixed raw parity and paired changes. No evaluation inputs in fitting.

First and rolling >=85% correctly accepted at catalog +/-90, both errors <1%. Same 22 enrolled, 387 development products. Report label-aware pooled limits separately. Improved within-image ordering may not transfer to a shared rejection threshold. No independent access.

## Results

From CameraLab after neighbor_cache.py run paired_rejection.py. All eight controls and every raw decision count reproduced. All 1920 calibration probe slots per full fit formed pairs across 240 spins. Between 759 and 854 slots per fit had tied hardest absent scores across shifts. [Training coverage](paired-rejection-fit.csv), [calibration](paired-rejection-cal.csv), [counts](paired-rejection.csv) and [bounds](paired-rejection-bounds.csv). Raw false pairs were 614/66704 first and 31306/3447136 rolling in every arm. First denominators 1408 and 1688. Rolling 68112 and 91672.

|Loss and inputs|First correct / unfamiliar|Rolling correct|Unfamiliar|Known wrong|Hindsight first / rolling|
|---|---:|---:|---:|---:|---:|
|Pointwise 8|1126 / 31|52874|1925|87|1136 / 51001|
|Double 8|1122 / 30|52744|1860|93|1136 / 50966|
|Paired 8|1147 / 37|54365|2454|118|1142 / 51039|
|Pointwise 15|1050 / 18|48203|1203|34|1150 / 50887|
|Double 15|1052 / 22|48343|1220|34|1151 / 50871|
|Paired 15|1062 / 19|48718|1096|53|1149 / 51059|

Paired 15 improved rolling hits by 515 and lowered unfamiliar accepts by 107 against pointwise 15. Against matched double mass the changes were +375 and -124. Wrong known accepts rose by 19 versus both. First unfamiliar accepts increased by one versus pointwise. Mean distinct unfamiliar calibration spins passing after refit shifted from 2 to 1.875 in paired 15 versus 3.125 in paired 8. No pass. All local-cap and relaxed hindsight maxima agreed. The best rolling two-threshold bound remains below 57896 required hits. Repeated development queries do not provide independent validation.
