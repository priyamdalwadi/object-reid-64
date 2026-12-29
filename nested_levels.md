# Cross-fitted agreement levels

Two reviewers approved a follow-up to [learned levels](levels.md). Following [out-of-fold calibration](https://scikit-learn.org/stable/modules/calibration.html), use four equal contiguous blocks within each fitting pool. Exclude every view and augmentation of the current inner block when fitting its discriminant maps. Use the fixed disjoint setup transformations. Assert rank at least 64 on the remaining 72 or 96 identities or stop. Collect the two factors once per valid held enrollment from original bytes. Pool them for the same four-level DP. Apply levels to the unchanged outer 96 or final 128 map, including both support paths.

Replay native and in-sample learned controls. Repeat all learned shape and padding arms with the nested fit. Keep [prior settings](levels.md) fixed. Report training and evaluation factor spread, true floor counts, usage and error, paired recognition and both false-match budgets. Smaller map fits may still bias the levels. No reserve use.

## Findings

Run [nested_levels.py](nested_levels.py) from CameraLab after levels. [Fitting diagnostics](nested-levels-fit.csv), [evaluation diagnostics](nested-levels-quality.csv), [all counts and paired changes](nested-levels.csv). All native and in-sample controls reproduced. The smallest inner ranks were 71 and 95 for the two fitting sizes, sufficient for 64 dimensions. All eligible training and evaluation divisors exceeded the 0.5 floor.

Final pool DINO factor means and SDs averaged 0.9895 and 0.0078 in sample versus 0.9552 and 0.0430 nested. Evaluation gave 0.9561 and 0.0394. For SigLIP the corresponding values were 0.9852 and 0.0114, 0.9528 and 0.0416, then 0.9551 and 0.0387. The earlier level concentration reflected a training distribution shift.

Of 417 valid records, DINO level counts were 16/53/122/226 and SigLIP 18/49/125/225. Equal-panel mean squared error fell from 0.001489 to 0.000198 and 0.000805 to 0.000184 respectively. Reciprocal error fell from 0.002203 to 0.000306 and 0.001235 to 0.000271. At most three of 116206 valid comparisons saturated per branch.

| Code | Shape | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---|---:|---:|---:|---:|---:|---:|
|PP16|pad|113|6|15625|959|9306|15|
|PP16|relative|114|7|15649|961|9702|15|
|PP16|region|113|9|15637|1118|9592|0|
|PP16|absolute|114|9|15597|1016|9108|15|
|GP16|pad|113|13|15843|1117|10582|0|
|GP16|relative|113|11|15798|1116|10098|0|
|GP16|region|112|14|15838|1482|10318|14|
|GP16|absolute|114|16|15925|1449|9988|14|

PP16 relative gained 115 and lost 102 hits versus native. It passed the first galleries but fell 59 hits short in rolling trials, with 353, 147 and 461 unfamiliar accepts per 33040. Of 961 pooled unfamiliar accepts, 856 involved previously flagged pair-directions. All GP16 arms exceeded the unfamiliar budget. Improving divisor reconstruction did not resolve cross-panel acceptance. No independent test or change in default.
