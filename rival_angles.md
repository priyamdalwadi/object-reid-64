# Four-start calibration of rival verification

[Uncertainty under shift](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) motivates testing calibration transfer. Keep [rival_fields](rival_fields.md) control, top1 and top3 models and all evaluation scores. Compare zero-only calibration with pooled 0/45/90/135 starts on the same 240 calibration products from [pose_fold](pose_fold.md). Use identical gate sweep, calibration raw cap .5% and unfamiliar cap .2% (top3 primary), .1% and .05% exploratory. No evaluation cutoffs.

Both reviewers expect possible recall loss. Check equal exposure and identity alignment, reproduce controls, report integer budgets and count distinct offending spins. Same +/-90, first and rolling galleries on 387 development products, 64 bytes, >=85% correct and both errors <1%. Repetition limits independence.

## Results

[Counts](rival-angles.csv), [threshold audit](rival-angles-audit.csv), [paired changes](rival-angles-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|all96_scaled_spread_1|1213 / 21|58100|1212|4576|70|57506|
|all96_scaled_spread_1_500|1231 / 31|58947|1832|11814|84|57506|
|all96_scaled_spread_1_1000|1204 / 23|57605|1391|10912|70|57506|
|all96_scaled_spread_1_2000|1176 / 13|56329|960|4686|56|57506|
|top1|1235 / 22|59163|1426|4576|84|58314|
|top1_500|1242 / 30|59595|1986|8844|84|58314|
|top1_1000|1214 / 18|58149|1476|8822|84|58314|
|top1_2000|1196 / 13|57373|1047|4642|84|58314|
|top3|1237 / 23|59362|1471|4576|91|58110|
|top3_500|1242 / 31|59495|1935|11220|89|58110|
|top3_1000|1225 / 23|58396|1532|11220|88|58110|
|top3_2000|1185 / 13|56876|999|3850|76|58110|

Run rival_angles.py from CameraLab after pose_fold and rival_fields. Suffix 500, 1000 or 2000 means 69, 34 or 17 unfamiliar calibration accepts allowed of 34560 and raw limit 8236/1647360. Unsuffixed controls reproduce. Audit cal rows count distinct offending spins separately for calibration and evaluation.

Top3_500 added 133 correct and 464 unfamiliar accepts (57 evaluation spins vs 46 before). Top1_2000 missed the first pooled recognition target by one hit (1196/1408, required 1197) but on rolling searches had 29235/34320 and 705/46632 in fold 0, 28138/33792 and 342/45040 in fold 1. Its 1047 unfamiliar accepts involve 38 products. No rolling pass. Even the minimum 960 unfamiliar accepts exceed the 916 limit. More starting angles do not solve category transfer. No threshold from the evaluation sweep was used.
